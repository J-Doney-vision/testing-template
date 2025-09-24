
import setuptools
import os

thelibFolder = os.path.dirname(os.path.realpath(__file__))
requirementPath = os.path.join(thelibFolder, 'requirements.txt')
install_requires = []
if os.path.isfile(requirementPath):
    with open(requirementPath) as f:
        install_requires = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setuptools.setup(
    install_requires=install_requires,
)