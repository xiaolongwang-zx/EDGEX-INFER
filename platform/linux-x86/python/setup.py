# Developer: xiaolong.wang
from setuptools import setup

setup(
    name="edgex-infer",
    version="0.1.0",
    description="EdgeX-Infer Python binding 鈥?edge AI inference framework",
    author="EdgeX Team",
    license="CC-BY-NC-4.0",
    python_requires=">=3.8",
    install_requires=["numpy", "opencv-python"],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
    ],
)
