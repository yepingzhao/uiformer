import setuptools

setuptools.setup(
    name="captioning",
    version="0.0.1",
    author="Yeping Zhao",
    author_email="",
    packages=setuptools.find_packages(),
    install_requires=[
        "torch>=1.13",
        "torchvision",
        "yacs",
        "lmdbdict",
        "h5py",
        "transformers",
        "einops",
    ],
)
