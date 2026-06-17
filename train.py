from __future__ import absolute_import, division, print_function

import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from accelerate import Accelerator

import captioning.models as models
import captioning.utils.eval_utils as eval_utils
import captioning.utils.misc as utils
import captioning.utils.opts as opts
from captioning.data.dataloader import *
from captioning.modules.loss_wrapper import LossWrapper
from captioning.utils.rewards import get_self_critical_reward, init_scorer


# tag train
def train(opt):
    utils.seed_everything(getattr(opt, "seed", 42))
    # Initialize accelerator
    accelerator = Accelerator()
    device = accelerator.device

    # ========================================
    # mark Build dataloader
    # ========================================
    loader = DataLoader(opt)
    opt.vocab_size = loader.vocab_size
    opt.seq_length = loader.seq_length

    # ========================================
    # mark Initialize infos
    # ========================================
    infos = {
        "iter": 0,
        "epoch": 0,
        "loader_state_dict": None,
        "vocab": loader.get_vocab(),
    }
    # Load old infos(if there is) and check if models are compatible
    if opt.start_from is not None and os.path.isfile(
        os.path.join(opt.start_from, "infos_" + opt.id + ".pkl")
    ):
        with open(os.path.join(opt.start_from, "infos_" + opt.id + ".pkl"), "rb") as f:
            infos = utils.pickle_load(f)
            saved_model_opt = infos["opt"]
            need_be_same = ["caption_model", "rnn_type", "rnn_size", "num_layers"]
            for checkme in need_be_same:
                assert getattr(saved_model_opt, checkme) == getattr(opt, checkme), (
                    "Command line argument and saved model disagree on '%s' " % checkme
                )
    infos["opt"] = opt

    # ========================================
    # mark Build logger
    # ========================================
    # naive dict logger
    histories = defaultdict(dict)
    if opt.start_from is not None and os.path.isfile(
        os.path.join(opt.start_from, "histories_" + opt.id + ".pkl")
    ):
        with open(
            os.path.join(opt.start_from, "histories_" + opt.id + ".pkl"), "rb"
        ) as f:
            histories.update(utils.pickle_load(f))

    # ========================================
    # mark Build model
    # ========================================
    opt.vocab = loader.get_vocab()
    model = models.setup(opt)
    del opt.vocab
    # Load pretrained weights:
    if opt.start_from is not None and os.path.isfile(
        os.path.join(opt.start_from, "model.pth")
    ):
        model.load_state_dict(
            torch.load(os.path.join(opt.start_from, "model.pth"), map_location=device)
        )

    # Wrap generation model with loss function(used for training)
    # This allows loss function computed separately on each machine
    lw_model = LossWrapper(model, opt)

    # ========================================
    # mark Build optimizer
    # ========================================
    if opt.noamopt:
        # assert opt.caption_model in [
        #     "transformer",
        #     "bert",
        #     "m2transformer",
        # ], "noamopt can only work with transformer"
        optimizer = utils.get_std_opt(
            model,
            optim_func=opt.optim,
            factor=opt.noamopt_factor,
            warmup=opt.noamopt_warmup,
        )
    elif opt.reduce_on_plateau:
        optimizer = utils.build_optimizer(model.parameters(), opt)
        optimizer = utils.ReduceLROnPlateau(
            optimizer,
            factor=opt.reduce_on_plateau_factor,
            patience=opt.reduce_on_plateau_patience,
        )
    else:
        optimizer = utils.build_optimizer(model.parameters(), opt)
    # Load the optimizer
    if opt.start_from is not None and os.path.isfile(
        os.path.join(opt.start_from, "optimizer.pth")
    ):
        optimizer.load_state_dict(
            torch.load(
                os.path.join(opt.start_from, "optimizer.pth"), map_location=device
            )
        )

    # Prepare everything with accelerator
    model, lw_model, optimizer, loader = accelerator.prepare(
        model, lw_model, optimizer, loader
    )

    # ========================================
    # mark Get ready to start
    # ========================================
    iteration = infos["iter"]
    epoch = infos["epoch"]
    # For back compatibility
    if "iterators" in infos:
        infos["loader_state_dict"] = {
            split: {
                "index_list": infos["split_ix"][split],
                "iter_counter": infos["iterators"][split],
            }
            for split in ["train", "val", "test"]
        }
    loader.load_state_dict(infos["loader_state_dict"])
    if opt.load_best_score == 1:
        best_val_score = infos.get("best_val_score", None)
    if opt.noamopt:
        optimizer._step = iteration
    # flag indicating finish of an epoch
    # Always set to True at the beginning to initialize the lr or etc.
    epoch_done = True
    reset_rl_optimizer_index = True
    # Assure in training mode
    lw_model.train()

    # Start training
    try:
        while True:
            # Stop if reaching max epochs
            if epoch >= opt.max_epochs and opt.max_epochs != -1:
                break

            if epoch_done:
                # mark RL loss optimizer switch
                if (
                    opt.self_critical_after != -1
                    and epoch >= opt.self_critical_after
                    and reset_rl_optimizer_index
                ):
                    opt.learning_rate_decay_start = opt.self_critical_after
                    opt.learning_rate_decay_rate = opt.learning_rate_decay_rate_rl
                    opt.learning_rate_decay_every = opt.learning_rate_decay_every_rl
                    opt.learning_rate = opt.learning_rate_rl
                    opt.noamopt = opt.noamopt_rl
                    opt.reduce_on_plateau = opt.reduce_on_plateau_rl
                    if opt.noamopt:
                        # assert opt.caption_model in [
                        #     "transformer",
                        #     "bert",
                        #     "m2transformer",
                        # ], "noamopt can only work with transformer"
                        optimizer = utils.get_std_opt(
                            model,
                            optim_func=opt.optim,
                            factor=opt.noamopt_factor,
                            warmup=opt.noamopt_warmup,
                        )
                    elif opt.reduce_on_plateau:
                        optimizer = utils.build_optimizer(model.parameters(), opt)
                        optimizer = utils.ReduceLROnPlateau(
                            optimizer,
                            factor=opt.reduce_on_plateau_factor,
                            patience=opt.reduce_on_plateau_patience,
                        )
                    else:
                        optimizer = utils.build_optimizer(model.parameters(), opt)

                    # Re-prepare model and optimizer only, keep other components unchanged
                    model, optimizer = accelerator.prepare(model, optimizer)
                    lw_model = LossWrapper(model, opt)
                    reset_rl_optimizer_index = False

                # mark structure loss optimizer switch
                if (
                    opt.structure_after != -1
                    and epoch >= opt.structure_after
                    and reset_rl_optimizer_index
                ):
                    opt.learning_rate_decay_start = opt.structure_after
                    opt.learning_rate_decay_rate = opt.learning_rate_decay_rate_rl
                    opt.learning_rate_decay_every = opt.learning_rate_decay_every_rl
                    opt.learning_rate = opt.learning_rate_rl
                    opt.noamopt = opt.noamopt_rl
                    opt.reduce_on_plateau = opt.reduce_on_plateau_rl
                    if opt.noamopt:
                        # assert opt.caption_model in [
                        #     "transformer",
                        #     "bert",
                        #     "m2transformer",
                        # ], "noamopt can only work with transformer"
                        optimizer = utils.get_std_opt(
                            model,
                            optim_func=opt.optim,
                            factor=opt.noamopt_factor,
                            warmup=opt.noamopt_warmup,
                        )
                    elif opt.reduce_on_plateau:
                        optimizer = utils.build_optimizer(model.parameters(), opt)
                        optimizer = utils.ReduceLROnPlateau(
                            optimizer,
                            factor=opt.reduce_on_plateau_factor,
                            patience=opt.reduce_on_plateau_patience,
                        )
                    else:
                        optimizer = utils.build_optimizer(model.parameters(), opt)

                    # Re-prepare model and optimizer only, keep other components unchanged
                    model, optimizer = accelerator.prepare(model, optimizer)
                    lw_model = LossWrapper(model, opt)
                    reset_rl_optimizer_index = False

                if not opt.noamopt and not opt.reduce_on_plateau:
                    # Assign the learning rate
                    if (
                        epoch > opt.learning_rate_decay_start
                        and opt.learning_rate_decay_start >= 0
                    ):
                        frac = (
                            epoch - opt.learning_rate_decay_start
                        ) // opt.learning_rate_decay_every
                        decay_factor = opt.learning_rate_decay_rate**frac
                        opt.current_lr = opt.learning_rate * decay_factor
                    else:
                        opt.current_lr = opt.learning_rate
                    utils.set_lr(optimizer, opt.current_lr)  # set the decayed rate

                # mark Assign the scheduled sampling prob
                if (
                    epoch > opt.scheduled_sampling_start
                    and opt.scheduled_sampling_start >= 0
                ):
                    frac = (
                        epoch - opt.scheduled_sampling_start
                    ) // opt.scheduled_sampling_increase_every
                    opt.ss_prob = min(
                        opt.scheduled_sampling_increase_prob * frac,
                        opt.scheduled_sampling_max_prob,
                    )
                    model.ss_prob = opt.ss_prob

                # If start self critical training
                if opt.self_critical_after != -1 and epoch >= opt.self_critical_after:
                    sc_flag = True
                    init_scorer(opt.cached_tokens)
                else:
                    sc_flag = False

                # If start structure loss training
                if opt.structure_after != -1 and epoch >= opt.structure_after:
                    struc_flag = True
                    init_scorer(opt.cached_tokens)
                else:
                    struc_flag = False
                if opt.drop_worst_after != -1 and epoch >= opt.drop_worst_after:
                    drop_worst_flag = True
                else:
                    drop_worst_flag = False

                epoch_done = False

            start = time.time()
            if opt.use_warmup and (iteration < opt.noamopt_warmup):
                opt.current_lr = (
                    opt.learning_rate * (iteration + 1) / opt.noamopt_warmup
                )
                utils.set_lr(optimizer, opt.current_lr)
            # Load data from train split (0)
            data = loader.get_batch("train")
            if accelerator.is_main_process:
                print("Read data:", time.time() - start)

            torch.cuda.synchronize()
            start = time.time()

            tmp = [
                data["fc_feats"],
                data["att_feats"],
                data["labels"],
                data["masks"],
                data["att_masks"],
            ]
            # Move data to device
            tmp = [_ if _ is None else _.to(device) for _ in tmp]
            fc_feats, att_feats, labels, masks, att_masks = tmp

            optimizer.zero_grad()
            model_out = lw_model(
                fc_feats,
                att_feats,
                labels,
                masks,
                att_masks,
                data["gts"],
                torch.arange(0, len(data["gts"])),
                sc_flag,
                struc_flag,
                drop_worst_flag,
            )

            if not drop_worst_flag:
                loss = model_out["loss"].mean()
            else:
                loss = model_out["loss"]
                loss = torch.topk(
                    loss,
                    k=int(loss.shape[0] * (1 - opt.drop_worst_rate)),
                    largest=False,
                )[0].mean()

            # Use accelerator.backward instead of loss.backward
            accelerator.backward(loss)
            if opt.grad_clip_value != 0:
                # Use accelerator's method for gradient clipping
                accelerator.clip_grad_value_(model.parameters(), opt.grad_clip_value)
            optimizer.step()
            train_loss = loss.item()
            torch.cuda.synchronize()
            end = time.time()

            # Only log on the main process
            if accelerator.is_main_process:
                if struc_flag:
                    print(
                        f"iter {iteration} (epoch {epoch}), train_loss = {train_loss:.3f}, lm_loss = {model_out['lm_loss'].mean().item():.3f}, struc_loss = {model_out['struc_loss'].mean().item():.3f}, time/batch = {end - start:.3f}"
                    )
                elif not sc_flag:
                    print(
                        f"iter {iteration} (epoch {epoch}), train_loss = {train_loss:.3f}, time/batch = {end - start:.3f}"
                    )
                else:
                    print(
                        f"iter {iteration} (epoch {epoch}), avg_reward = {model_out['reward'].mean():.3f}, time/batch = {end - start:.3f}"
                    )
            # Update the iteration and epoch
            iteration += 1
            if data["bounds"]["wrapped"]:
                epoch += 1
                epoch_done = True

            # Write the training loss summary
            if iteration % opt.losses_log_every == 0 and accelerator.is_main_process:

                if opt.noamopt:
                    opt.current_lr = optimizer.param_groups[0]["lr"]
                elif opt.reduce_on_plateau:
                    opt.current_lr = optimizer.current_lr

                # ==================== swanlab ====================
                if "swanlab" in sys.modules:
                    swanlab.log({"train_loss": train_loss}, step=iteration)

                    swanlab.log({"learning_rate": opt.current_lr}, step=iteration)
                    swanlab.log({"scheduled_sampling_prob": model.ss_prob}, iteration)
                    if sc_flag:
                        swanlab.log(
                            {"avg_reward": model_out["reward"].mean()}, iteration
                        )
                    elif struc_flag:
                        swanlab.log(
                            {"lm_loss": model_out["lm_loss"].mean().item()},
                            iteration,
                        )
                        swanlab.log(
                            {"struc_loss": model_out["struc_loss"].mean().item()},
                            iteration,
                        )
                        swanlab.log(
                            {"reward": model_out["reward"].mean().item()}, iteration
                        )
                        swanlab.log(
                            {"reward_var": model_out["reward"].var(1).mean()},
                            iteration,
                        )

                histories["loss_history"][iteration] = (
                    train_loss if not sc_flag else model_out["reward"].mean()
                )
                histories["lr_history"][iteration] = opt.current_lr
                histories["ss_prob_history"][iteration] = model.ss_prob

            # update infos
            infos["iter"] = iteration
            infos["epoch"] = epoch
            infos["loader_state_dict"] = loader.state_dict()

            # ========================================
            # mark make evaluation on validation set, and save model
            # ========================================
            if iteration % opt.rp_decay_every == 0 and accelerator.is_main_process:
                # eval model
                eval_kwargs = {
                    "split": opt.split,
                    "dataset": opt.input_json,
                    "id": opt.id,
                    "iteration": iteration,
                }
                eval_kwargs.update(vars(opt))
                val_loss, predictions, lang_stats = eval_utils.eval_split(
                    model, lw_model.crit, loader, eval_kwargs
                )

                if opt.reduce_on_plateau:
                    if "CIDEr" in lang_stats:
                        optimizer.scheduler_step(-lang_stats["CIDEr"])
                    else:
                        optimizer.scheduler_step(val_loss)

                # ==================== swanlab ====================
                if "swanlab" in sys.modules:
                    swanlab.log({"val_loss": val_loss}, step=iteration)
                    if lang_stats is not None:
                        for k, v in lang_stats.items():
                            swanlab.log({f"{k}": v}, step=iteration)

                histories["val_result_history"][iteration] = {
                    "loss": val_loss,
                    "lang_stats": lang_stats,
                    "predictions": predictions,
                }

                # Save model if is improving on validation result
                if opt.language_eval == 1:
                    current_score = lang_stats["CIDEr"]
                else:
                    current_score = -val_loss

                best_flag = False

                if best_val_score is None or current_score > best_val_score:
                    best_val_score = current_score
                    best_flag = True
            if (
                iteration % opt.save_checkpoint_every == 0
                and not opt.save_every_epoch
                and accelerator.is_main_process
            ) or (epoch_done and opt.save_every_epoch and accelerator.is_main_process):
                # Dump miscalleous informations
                infos["best_val_score"] = best_val_score

                utils.save_checkpoint(opt, model, infos, optimizer, histories)
                if opt.save_history_ckpt:
                    utils.save_checkpoint(
                        opt,
                        model,
                        infos,
                        optimizer,
                        append=(str(epoch) if opt.save_every_epoch else str(iteration)),
                    )

                if best_flag:
                    utils.save_checkpoint(opt, model, infos, optimizer, append="best")

    except (RuntimeError, KeyboardInterrupt):
        # Only save checkpoints on the main process
        if accelerator.is_main_process:
            print("Save ckpt on exception ...")
            utils.save_checkpoint(opt, model, infos, optimizer)
            print("Save ckpt done.")
            stack_trace = traceback.format_exc()
            print(stack_trace)


# tag __main__
if __name__ == "__main__":
    opt = opts.parse_opt()
    # opt.input_att_dir = "data/uico/features/uico_clip_large_l6"  # xxx
    # opt.checkpoint_path = "experiments/test"

    if opt.self_critical_after == -1 and opt.structure_after == -1:
        xe_epochs = opt.max_epochs

        if opt.noamopt:
            xe = f"_xe{xe_epochs}_wu{opt.noamopt_warmup:.0e}"
        elif not opt.noamopt and not opt.reduce_on_plateau:
            xe = f"_xe{xe_epochs}_lr{opt.learning_rate:.1e}"
        after = ""
    elif opt.self_critical_after != -1 or opt.structure_after != -1:
        xe_epochs = max(opt.self_critical_after, opt.structure_after)
        after_epochs = opt.max_epochs - xe_epochs

        xe = f"_xe{xe_epochs}_wu{opt.noamopt_warmup:.0e}"
        after = f"_sc{after_epochs}_lr{opt.learning_rate_rl:.1e}_{opt.reduce_on_plateau_factor}_{opt.reduce_on_plateau_patience}"
    else:
        xe = ""
        after = ""

    if "uico" in opt.input_att_dir:
        dataset = "uico"
    elif "coco" in opt.input_att_dir:
        dataset = "coco"

    exp_name = (
        f"{opt.caption_model}_l{opt.N_enc}_d{opt.d_model}"
        + f"_{dataset}"
        + f"_bs{opt.batch_size}"
        + f"{xe}"
        + f"{after}"
        + f"_{opt.grad_clip_mode}{opt.grad_clip_value}"
    )
    print("Experiment:", exp_name)
    Path(opt.checkpoint_path).mkdir(parents=True, exist_ok=True)

    # ========================================
    # mark Swanlab
    # ========================================
    import swanlab  # option

    # swanlab = None  # option
    if "swanlab" in sys.modules:
        swanlab.init(
            project="UIFormer",
            experiment_name=exp_name,
            config=opt,
            # resume=True, # xxx
        )
    train(opt)
