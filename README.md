# CS 4641 Project

# Team

- Michael Vaden
- Arjun Sheshadri
- Akhil Ganesan
- Caleb Keener
- Jack Warren

# Schedule

- Project Proposal: October 3rd
- Peer Evalutation: October 3rd
- Project Midpoint Review: November 7th
- Peer Evaluation: November 7th
- Final Project Due: December 2nd
- Peer Evaluation: December 2nd

# CARLA Setup

This project uses the CARLA simulator for testing autonomous driving algorithms. The CARLA simulator provides various functionalities for controlling simulated vehicles programatically. Additionally, we use a dataset that contains images taken from CARLA. More information can be found about CARLA [here](https://carla.org/).

To set up CARLA, we can use their Docker container. We are using CARLA version 0.9.16.

## Starting the Docker Container

The `docker-compose.yml` file in this directory provides the necessary setup to install and run CARLA using a single command. Additionally, the `Makefile` contains several commands to simplify the setup on Linux. Equivalent commands can be found out for Windows, but there is currently no MacOS support for CARLA. On Windows, it is preferable to use WSL with Ubuntu. Make sure you have GNU Make, Docker and Docker Compose installed, then type

```
make carla-start
```

This command should pull the correct CARLA Docker container and launch you into an interactive terminal.

## Starting the CARLA GUI

You can use the below command to launch the CARLA GUI.

```
make carla-gui
```

If you have issues related to NVIDIA, then you are likely missing the `nvidia-container-toolkit`. You can find out how to install that [here](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html). It is a good idea to restart your computer after installing it.

## Installing the Conda Environment

Under the `./environment` directory, there are Conda environment files you can use to download the required python packages.

## Running an Example

You can find many example CARLA programs in the `./carla_api/PythonAPI/examples` directory. You can run one of them using the Conda environment created.