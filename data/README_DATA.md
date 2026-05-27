# Data Acquisition (CRAWDAD Policy)

To comply with the CRAWDAD (Community Resource for Archiving Wireless Data At Dartmouth) end-user license agreement, we do not distribute the raw or processed dataset directly in this repository.

**To reproduce this research, please follow these steps:**
1. Request access and download the `due/packet-delivery` dataset from the official CRAWDAD repository: [https://crawdad.org/due/packet-delivery/](https://crawdad.org/due/packet-delivery/)
2. Extract the downloaded archive.
3. Place the raw trace files into this `/data/` directory.
4. Run `python src/00_preprocess_crawdad.py` to generate the `master_metadata_features_48k.csv` file required for the evaluation scripts.