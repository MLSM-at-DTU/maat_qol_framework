MAAT uses some funcionalities from external packages (some developed by other people and other developed specifically for MAAT).

The preferred way to work with external packages is to have a external repository and copy/clone that repository as a submodule of this repository. Once cloned, externals packages may work out-of-the-box, or may need to be compiled locally. Please refer to the instruction manual on how each may be setup.

To add further external dependencies, one may add new submodules. 
You can add a submodule to a repository like this:

````
git submodule add git@github.com:path_to/submodule.git path-to-submodule
````
