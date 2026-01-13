# Stable Tree Labelling

Stable Tree Labelling is a dependency to speed up shortest path computation using indexing of graph (i.e., transport network) using dynamic road networks (i.e., dynamically updated weights/travel time).
This an external package that uses resources from:
- Code repository: [Github](https://github.com/mufarhan/stable_tree_labelling)
- Article: [arXiv](https://arxiv.org/abs/2501.17379)

If you have cloned the MA'AT repository as previously stated (including the submodules) this package will already be located in `~/maat_rl_intro/stable_tree_labelling`. We now only need to build it. To build the repository let's move our terminal location to where the package is located using:

```shell
cd ~/maat_rl_intro/table_tree_labelling
```

Now you'll have to edit the `Makefile` file. You'll have to configure the build library locations to match you environment setup. If you are following the install intructions for a fresh install, this most likely entails changing the `user` in the paths to your specific user. This can be done using any text editing software or with `nano` in the terminal:

```shell
nano Makefile
```

You will need to change the following paths with your specific user or how you setup your environment:

![stl_config_build](../img/stl_config_build.png)


Finally, you can build the library using:

```shell
make
```
