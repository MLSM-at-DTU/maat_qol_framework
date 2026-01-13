# Instructions to run a training run for the reinforcement learning agent

1. Make sure the machine you are trying to use has enough resources available for the training run you are trying to setup. This entails making sure that enough, e.g., CPU cores, RAM memory, GPU resources, are available. If you are unsure, or see that someone else is already using many resources try to reach out to that person and evaluate whether a new run will block resources or disrupt other people's work.

2. Once you are sure you are able to do a training run, start by activating you Python environment. E.g.,

```shell

micromamba activate maat

```

3. Then making sure you are in the correct directory. Our code for running training runs are setup in the following manner:

```shell

maat_rl_intro/
├── ...
├── reinforcement_learning/
├── ...
├── e2e_experiments/
│   ├── configs/
│   ├── ...
└── └── overall_script.py

```

You need to be in the correct experiment folder. E.g., for the `e2e_experiments` you'd need to do:
```shell

cd ~/maat_rl_intro/e2e_experiments/

```

In this directory, you have the `overall_script.py`, which contains the main code for running your training run. In the `configs` directory, you may have multiple yaml files, with each having a specific configuration for a training run. You'll need to create the appropriate `.yaml` file specific to what training run you need to setup. Make sure all paremeters are correct, including training run name and file name, or you may risk overwriting some previous model checkpoints.

4. Finally, if everything has been setup correctly, you can run your experiment using:

```shell

python overall_script.py --config-name economic_rf_1

```






