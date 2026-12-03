# Fibrillar adhesive simulation

This repository contains Python and MATLAB implementations for simulating the detachment of bio-inspired fibrillar adhesives consisting of discrete fibrils supported by an elastic half-space, with the possibility of including defects and misalignment.
This repository is meant as an accessible tool to understand and investigate how surface defects, varying geometries, and specific physical parameters affect the maximum adhesive force and displacement during a quasi-static pull-off event.

## 📊 Key Features

* **Code architecture:** The codebase is separated into dedicated modules for geometry generation, mechanical kernel construction, solver execution, and output logging.

* **Geometries:** Users can generate square or triangular fibril lattices configured in circular or square shapes.

* **Imperfections:** It is possible to introduce a macroscopic circular defect, specifying the exact area ratio and coordinate location. Moreover, one can consider misalignment between the rigid surface and the fibrils.

* **Solvers:** Features an event-driven engine that utilizes either a direct Matrix method or a Fast Fourier Transform (FFT-PCG) solver. The FFT method is automatically recommended for high fibril counts to ensure optimal performance.

* **Data export:** It is possible to save simulation states, topology, and force-displacement arrays for future analysis.

## 📂 Code structure
The code consists of four functional modules (geometry, kernel, solver, and output) and the main execution script.

```bash
/Fibrillar adhesion model
|-- /modules                    
|   |-- geometry.m              % Module 1: generate grids and masks
|   |-- kernel.m                % Module 2: construction of matrix/kernel
|   |-- solver.m                % Module 3: event-driven loop
|   |-- output.m                % Module 4: plot and save
|-- main.m                      % Setup problem and run solver
\end{verbatim}
```

## 🛠️ Installation & Requirements
### MATLAB
The code was developed and tested with MATLAB R2025b on Ubuntu 24.04.

### Python
The code was developed and tested with Python 3.12.3 on Ubuntu 24.04 and libraries as detailed in requirements.txt, i.e.,

You can install the used packages via
```bash
pip install -r requirements.txt
```

### 🚀 Graphical User Interface (GUI) for the Python version

The Python implementation features an interactive GUI built with Tkinter. It allows users to easily input geometry, adjust defect mapping, and tweak physical parameters like dimensionless spacing and Poisson's ratio. Once the simulation runs, the application renders the adhesive topology and the resulting force-displacement curve in dedicated tabs.

<img width="1440" height="868" alt="image" src="https://github.com/user-attachments/assets/fe885651-394f-4212-a49c-d5a4330a21be" />

<img width="1440" height="868" alt="image" src="https://github.com/user-attachments/assets/aa554403-d965-427b-af8b-f32915909768" />

<img width="1440" height="868" alt="image" src="https://github.com/user-attachments/assets/1331ec34-6faf-486d-87c0-4d3d13742777" />


## 📝 Citation
If you find this code or our methodology useful in your research, please consider citing our paper: 
https://doi.org/10.48550/arXiv.2612.03540 (preprint)
