"""
setup.py — Package configuration for the AI Face Detection System.

This file enables:
    pip install -e .        # editable (dev) install
    python setup.py sdist   # source distribution
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read long description from README
long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="ai-face-detection-system",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Professional real-time AI face detection application using OpenCV and CustomTkinter",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/face-detection-app",
    packages=find_packages(exclude=["tests*", "docs*"]),
    python_requires=">=3.9",
    install_requires=[
        "opencv-python>=4.9.0",
        "numpy>=1.26",
        "customtkinter>=5.2.2",
        "Pillow>=10.3.0",
    ],
    extras_require={
        "sound": ["playsound==1.3.0"],
        "dev": [
            "pytest>=8.1.0",
            "pytest-cov>=5.0.0",
            "black>=24.0.0",
            "ruff>=0.4.0",
            "mypy>=1.9.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "facedetect=src.main:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    keywords="face detection opencv computer vision ai haar cascade tkinter",
    include_package_data=True,
    package_data={
        "": ["models/*.xml", "assets/**/*"],
    },
)
