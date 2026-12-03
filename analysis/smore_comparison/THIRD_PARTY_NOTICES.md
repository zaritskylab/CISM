# SMORE attribution and CPU compatibility code

Upstream SMORE: https://github.com/zsamadi/SMORE

Pinned commit: `580338e5ffd473a011d9f1a658df138a42824417`.

Reference: Samadi, Zainalabedin, Kai Hao, and Amjad Askary. “SMORE: spatial motifs reveal patterns in cellular architecture of complex tissues.” Genome Biology 26, 3 (2025). https://doi.org/10.1186/s13059-024-03467-5

The upstream checkout is an external dependency and remains unchanged. The files `smore_matlab_shims/scoreWords.m`, `seedEnrichsCount.m`, and `URPEN.m` are adapted from the corresponding upstream functions. CPU changes replace unconditional GPU operations with CPU operations and parallel path sampling with serial sampling. These adaptations are not presented as upstream-authored changes or as guarantees of CPU/GPU numerical identity.

The original license notice for the adapted source follows.

```text
MIT License

Copyright (c) 2024 Zain Samadi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
