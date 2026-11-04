Python port of Algebraic Contours code.

# Installation Instructions
1. Download the Docker image from the following link:
[https://github.com/mk39-png/py-algebraic-contours/releases/download/v1.0.0-thesis-submission/pyac-experiments.tar.bz2](https://github.com/mk39-png/py-algebraic-contours/releases/download/v1.0.0-thesis-submission/pyac-experiments.tar.bz2)

2. Enter the same folder containing `pyac-experiments.tar.bz2` with your choice of terminal

3. With the Docker engine running on the host system, run the following command in your choice of terminal: 
`docker load -i pyac-experiments.tar.bz2`

4. After the Docker Image has been loaded, create a Docker container

5. Within the Docker container, navigate to the folder: 
`/usr/src/app/py-algebraic-contours/experiments`

6. From `/usr/src/app/py-algebraic-contours/experiments`, run the following script to execute the evaluations:
 `xvfb-run python run_experiments.py`

7. You can track the progress of the evaluation inside the Log file in the folder: `/usr/src/app/py-algebraic-contours/experiments/results/logs`

8. You can see the qualitative and quantitative results of both ASOC and PYAC inside the folder: `/usr/src/app/py-algebraic-contours/experiments/results/logs`
