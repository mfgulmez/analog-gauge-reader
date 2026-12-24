from setuptools import setup, find_packages

setup(
    name='ManometerApp',
    version='1.0',
    packages=find_packages(),
    install_requires=[
        'opencv-python>=4.10.0.84',
        'numpy>=1.26.4,<2.0',
        'openpyxl>=3.1.4',
        'easyocr>=1.7.1',
        'PyQt6>=6.9.1',
        'ultralytics>=8.3.83'
    ],
    entry_points={
        'console_scripts': [
            'manometer-app = App:main',
        ],
    },
)