# Presentations

1. [FEMA NFIP claim severity](fema-claim-severity.pptx) follows the claim-data audit, payment benchmarks, neural comparison, and storm-surge follow-up.
2. [Satellite flood mapping](satellite-flood-mapping.pptx) follows the shift to pixel-level flood segmentation. It shows how the U-Net was trained, compares the Kuro Siwo models, and presents GEOID-Flood on a separate slide. The PowerPoint speaker notes are paced for ten minutes.

The presentations use different targets and evaluation units. FEMA reports payment error per claim. The radar study reports overlap, recall, and false alarms for mapped cells, with mean overlap and mean recall averaged across events containing labeled flooding.

## Data sources

- FEMA building payments and claim fields come from the OpenFEMA redacted NFIP claims release. [FEMA NFIP Redacted Claims v3](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3)
- The radar pilot uses Sen1Floods11, introduced by Bonafilia et al. (2020). The France and Peru maps in the final talk use the Kuro Siwo WebDataset, introduced by Bountos et al. (2024). The illustrations crop, pool or colorize the source scenes and reference labels. [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) · [Kuro Siwo release](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset)
- The external evaluation uses GEOID-Flood v1.1, introduced by Chiriaco et al. (2026). It includes modified Copernicus Sentinel-1 data and Copernicus Emergency Management Service Rapid Mapping products, © European Union. [GEOID-Flood release](https://huggingface.co/datasets/links-ads/geoid-flood) · [GEOID-Flood paper](https://arxiv.org/abs/2608.02315)
