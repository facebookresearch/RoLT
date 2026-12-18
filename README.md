<div align="center">

<h1><img src="assets/logo.svg" width="56" align="absmiddle" alt="RoLT logo">&nbsp; RoLT: Robot Learning with Text</h1>

<p>
<a href="#"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"></a>
<a href="#"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Models-Coming_soon-ffcc4d?style=for-the-badge" alt="Models: coming soon"></a>
<a href="#license"><img src="https://img.shields.io/badge/License-TBD-6e7781?style=for-the-badge" alt="License"></a>
</p>

<p>
<a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
<a href="docs/README.md">Docs</a> &nbsp;·&nbsp;
<a href="#citation">Citation</a>
</p>

<h3>Don't work on VLAs, just VLMs.</h3>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/needs-dark.svg">
  <img src="assets/needs.svg" width="880" alt="Robot learning only needs a standard, small, open VLM, sparse actions written as text, and 2 history images. It does not need most VLA designs: action heads or experts, special action tokens, action normalization, complex losses, heavy data augmentation, or separate VLA pre-training.">
</picture>

</div>

<p align="center">
  <img src="assets/teaser.gif" width="100%" alt="RoLT rollouts">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
    <img src="assets/results.svg" width="880" alt="Real-time success rates: LIBERO 98.5%, RoboTwin 2.0 88.5%, RoboCasa GR-1 59.9%">
  </picture>
  <br>
  <sub>Success rate with the robot never waiting for the model: real-time execution at the full control rate on one H100.</sub>
</p>

<p align="center"><b>▶ Full demo</b></p>

<!-- Demo video: in the GitHub web editor, replace the next line by dragging the mp4 into the editor. -->
https://github.com/user-attachments/assets/REPLACE-WITH-DEMO-VIDEO

## Quick start

```bash
git clone https://github.com/facebookresearch/RoLT.git && cd RoLT
bash scripts/setup.sh

bash scripts/train.sh libero      # LIBERO
bash scripts/eval.sh  libero
bash scripts/train.sh robotwin    # RoboTwin 2.0
bash scripts/eval.sh  robotwin
bash scripts/train.sh gr1         # RoboCasa GR-1
bash scripts/eval.sh  gr1
```

## License

To be determined by the open-source release review. Parts of the code derive from
[VLA-0](https://github.com/NVlabs/vla0) and [vla0-trl](https://github.com/MilkClouds/vla0-trl) (CC BY-NC 4.0);
see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Citation

```bibtex
@article{rolt2026,
  title   = {RoLT: Robot Learning with Text},
  author  = {TBD},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
