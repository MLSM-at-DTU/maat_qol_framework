# This is a MAAT dependency. Please be careful when changing, moving or deleting this repository.

# Generate Fast Lines

We use this dependency to speed up passing a network graph to STL based file system. In essence, it exposes C/Cython code as python code to enable lists of strings to be written to a text file very quickly.
To build/install the repository run the following commands from the terminal:

```shell
cd ~/maat_rl_intro/external_packages/generate_fast_lines_cython
python setup.py build_ext --inplace
```
