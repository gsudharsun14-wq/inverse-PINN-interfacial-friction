# Identifying interfacial friction in condensation from local heat transfer experimental data using inverse PINNs

Code and data accompanying the manuscript

> S. Govindaraj, F. Barghi Golezani, S. Khodakarami, C. R. Kharangate,
> *Identifying interfacial friction in condensation from local heat transfer experimental data using inverse PINNs*,
> submitted to Computer Methods in Applied Mechanics and Engineering (2026).

**Status:** The code and data will be released in this repository upon publication of the article.
They will also be archived on Zenodo: https://doi.org/10.5281/zenodo.25023661

## Planned contents

- **Data:** processed database of 498 flow condensation tests performed on the International Space Station
  (local heat transfer coefficients, qualities and operating conditions at 133,221 axial nodes)
- **Newton–Raphson solver** for the annular condensation model
- **Forward PINN:** windowed physics-informed neural networks trained by the Levenberg–Marquardt method
- **Inverse PINN:** identification of the interfacial friction factor closure from heat transfer data,
  including synthetic-data tests and five-fold cross-validation
- **Symbolic regression:** PySR scripts and resulting formulas for the network closure

## Authors

Sudharsun Govindaraj, Farshad Barghi Golezani, Chirag R. Kharangate
Department of Mechanical and Aerospace Engineering, Case Western Reserve University, Cleveland, Ohio, USA

Siavash Khodakarami
Division of Applied Mathematics, Brown University, Providence, Rhode Island, USA

## Citation

If you use this code or data, please cite the article above (full reference to be added upon publication).

## License

Creative Commons Attribution 4.0 International (CC BY 4.0)
