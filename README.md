<div align="center">

<h1><img src="assets/logo.svg" width="56" align="absmiddle" alt="RoLT logo">&nbsp; RoLT: Robot Learning with Text</h1>

<p>
<a href="https://arxiv.org/abs/2612.30082"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"></a>
<a href="#"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Models-Coming_soon-ffcc4d?style=for-the-badge" alt="Models: coming soon"></a>
</p>

<img src="assets/teaser.gif" width="100%" alt="Robot learning only needs standard VLMs, for both System-1 (RoLT) and System-2 (Astra) policies. We don't need VLAs: no action heads or experts, special action tokens, action normalization, complex losses, heavy data augmentation or separate VLA pre-training.">

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
    <img src="assets/results.svg" width="880" alt="Success rates: LIBERO 99.1%, RoboTwin 2.0 88.9%, RoboCasa GR-1 61.0%">
  </picture>
</p>

<h3 align="center">Watch the full video:</h3>

https://github.com/user-attachments/assets/1164a570-aa0c-4976-bb02-c43bd5b8e526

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

## Citation

```bibtex
@article{cai2026rolt,
  title   = {RoLT: Robot Learning with Text},
  author  = {Cai, Zhipeng and Ma, Shugao and Yang, Xitong and Liu, Beibei and An, Sizhe and Wang, Robert and Engel, Jakob},
  journal = {arXiv preprint arXiv:2612.30082},
  year    = {2026}
}
```

## Contact

Zhipeng Cai ([homepage](https://zhipengcai.github.io/), [czptc2h@gmail.com](mailto:czptc2h@gmail.com))

## License

RoLT is CC BY-NC 4.0 licensed, as found in the [LICENSE](LICENSE) file.
