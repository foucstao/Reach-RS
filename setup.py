from setuptools import find_packages, setup
setup(name='reach-rs', version='1.0.0', packages=find_packages(), python_requires='>=3.8', install_requires=['cloudpickle==3.1.0', 'gymnasium==0.28.1', 'numpy==1.23.5', 'pyyaml==6.0.2', 'safety-gymnasium==1.0.0', 'torch==2.0.1', 'tqdm==4.67.1'])
