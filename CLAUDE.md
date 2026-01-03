# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Python visualization demos using matplotlib and numpy.

## Running Visualizations

```bash
python3 three_body.py      # Interactive three-body problem simulation
python3 visualizations.py  # Basic matplotlib examples (saves to PNG)
```

## Dependencies

- numpy
- matplotlib
- scipy (optional, for advanced integration)

## Three-Body Simulation

`three_body.py` demonstrates chaos through sensitive dependence on initial conditions:
- Side-by-side comparison of original vs 0.001% perturbed initial conditions
- 5 preset scenarios: chaos, figure8, pythagorean, lagrange, hierarchical
- Keyboard controls: SPACE (pause), R (reset), 1-5 (scenarios), +/- (speed), T (trails)
