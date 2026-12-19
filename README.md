<div align="center">

<h1><img src="assets/logo.svg" width="56" align="absmiddle" alt="RoLT logo">&nbsp; RoLT: Robot Learning with Text</h1>

<p>
<a href="#"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"></a>
<a href="#"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Models-Coming_soon-ffcc4d?style=for-the-badge" alt="Models: coming soon"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-6e7781?style=for-the-badge" alt="License: CC BY-NC 4.0"></a>
</p>

<p>
<a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
<a href="docs/README.md">Docs</a> &nbsp;·&nbsp;
<a href="#citation">Citation</a>
</p>

<h3>Standard VLMs are surprisingly good robot learners</h3>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/needs-dark.svg">
  <img src="assets/needs.svg" width="880" alt="(System-1) robot learning only needs standard VLMs, sparse actions written as text, more than 1 frame, and planning while executing. We don't need VLAs: action heads or experts, special action tokens, action normalization, complex losses, heavy data augmentation, or separate VLA pre-training.">
</picture>

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
    <img src="assets/results.svg" width="880" alt="Success rates: LIBERO 99.1%, RoboTwin 2.0 88.9%, RoboCasa GR-1 61.0%">
  </picture>
</p>

<!-- Demo video: in the GitHub web editor, replace the next line by dragging the mp4 into the editor. -->


https://github.com/user-attachments/assets/2d130aef-5e98-4ac6-a9dd-8c4483757796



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

RoLT is CC BY-NC 4.0 licensed, as found in the [LICENSE](LICENSE) file. Parts of the code derive from
[VLA-0](https://github.com/NVlabs/vla0) and [vla0-trl](https://github.com/MilkClouds/vla0-trl), also CC BY-NC 4.0;
see [NOTICE](NOTICE).

## Citation

```bibtex
@article{rolt2026,
  title   = {RoLT: Robot Learning with Text},
  author  = {TBD},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
