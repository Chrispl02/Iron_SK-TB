# Iron_SK-TB
Title: Electronic structure of ferromagnetic iron using the Slater-Koster Tight binding
method
This project focuses on developing a Slater-Koster tight-binding (TB) model for calculating the electronic properties of ferromagnetic body-centered cubic (bcc) iron (Fe). The goal is to compute the band structure, density of states (DOS) using the tetrahedron method, the Fermi sur- face, and the magnetic moment of the material.

## Description of modules
/data/ saves integral tables from Papaconstantopoulos and irreducible points for DoS calculation
/output/ saves some plots from running the code
/document/ saves the manuscript of the work
/src/ saves the modules
  main.py Main script to execute all the processing, invokes the whole modules
  crystal.py construct the neighbors and reciprocal space, and calls the irreducible points for bcc
  hamiltonian.py core of the calculation. construct the hamiltonian and solve the secular equation
  dos.py uses crystal and hamiltonian classes to construct DoS and pDoS with tetrahedra method
  fermi.py given a kmesh obtain the fermi surface using an external library, and calcualtes the fermi velocities
  analysis.py there is grouping function, plotting functions and printing functions

## How to use
Compile:
``` python main.py ```

if you want to obtain the main results. Compile:
``` python crystal.py ```

if you want to obtain the neighbors and irreducible space

