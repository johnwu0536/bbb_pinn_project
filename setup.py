#!/usr/bin/env python3
"""
BBB-PINN: Physics-Informed Neural Network for Blood-Brain Barrier Penetration Prediction
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="bbb-pinn",
    version="1.0.0",
    author="BBB-PINN Research Team",
    author_email="bbb-pinn@example.com",
    description="Physics-Informed Neural Network for Blood-Brain Barrier Nanoparticle Penetration Prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/bbb-pinn/bbb-pinn",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "isort>=5.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "bbb-pinn-train=scripts.train:main",
            "bbb-pinn-predict=scripts.predict:main",
            "bbb-pinn-evaluate=scripts.evaluate:main",
        ],
    },
)
