# Bachelor Thesis: MmWave FMCW Radar real-time Eye Blink Detection
This directory contains all code worth mentioning developed within the thesis project.

The sub-directories are organized as follows.


## Directory list

| Directory | Description |
| :--- | :--- |
| **mmwave-radar-eye-blink-detection/** | Contains everything eye-blink detection related. This includes the real-time implementation of the eye blink detection system itself as well as some Jupyter Notebooks used for research and development.|
| **xWRL6432-adc-reader/** | Contains the developed Python DCA1000EVM ADC data reader module for the IWRL6432. This is used for data acquisition with the real-time eye blink detection system. |
| **mmwave-spi-ftdi-reader/** | Contains the developed Python SPI FTDI reader module used for data capture via SPI.|
| **ti_iwrl6432_spi_data_stream/** | Contains the firmware for the IWRL6432 required for SPI data streaming. It is based on a previous university project and adaptions were made to better handle different configuration parameters and implement SPI streaming.|