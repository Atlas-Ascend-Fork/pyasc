# pyasc

English | [简体中文](./README.md)

> [!IMPORTANT]
> Pre-release v9.x tags (such as v9.0.0) introduced externally during early development will be removed. Subsequent releases follow Semantic Versioning starting from the current v1.x line.

## 🔥 Latest News

- [2025/11] Initial release of the pyasc project.

## 🚀 Overview

pyasc is a programming language for writing high-efficiency custom operators with native support for standard Python syntax. Operator programs written in pyasc are compiled by the compiler and scheduled at runtime to execute on Ascend AI processors.
pyasc programming APIs correspond one-to-one with Ascend C class library APIs to provide equivalent programming capabilities and are being progressively opened. For the support scope and constraints of pyasc programming APIs, refer to [Ascend C API](https://hiascend.com/document/redirect/CannCommunityAscendCApi). For the abstract hardware architecture and programming model concepts required for operator programming, refer to [Ascend C Operator Development](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC). Supported AI processors include Atlas A3 training/inference products and Atlas A2 training/inference products.

## 🔍 Directory Structure

The key directories are as follows:

```shell
├── bin                 # Utility binaries
├── docs                # Documentation
│   ├── figures         # Documentation figures
│   └── python-api      # API documentation
├── examples            # Operator development samples for reference
├── include             # Backend header files and td files
│   └── ascir             ## ascir header files and td files
├── lib                 # Backend source files
│   ├── Dialect           ## MLIR dialect definition source files
│   ├── TableGen          ## TableGen extension source files
│   └── Target            ## MLIR target code translation source files
├── scripts             # Helper scripts directory
├── python              # Python frontend source code
│   ├── asc               ## User-facing Python package (primary contents of published wheel packages; other code is packaged on demand)
│   ├── src               ## pybind C++ binding source code
│   ├── test              ## Python test suites
└── test                # Backend test suites
    ├── Dialect           ## MLIR dialect definition module test cases
    ├── Target            ## MLIR target code translation module test cases
    └── tools             ## Backend tool test cases
```

## ⚡️ Quick Start

To quickly get started with pyasc, refer to the following step-by-step guides:

- [Building from Source](https://gitcode.com/cann/pyasc/blob/master/docs/quick_start.md): Environment setup, compilation and execution, and local verification.
- [Running Samples](./examples/README.md): End-to-end sample execution guide.

## 📖 Tutorials

To explore the project in depth or contribute to pyasc, refer to the following detailed guides:

- [API List](https://gitcode.com/cann/pyasc/blob/master/docs/python-api/index.md): Quick reference for Ascend C Python APIs provided by this project.
- [Debugging and Profiling](https://gitcode.com/cann/pyasc/blob/master/docs/op_debug_prof.md): Common operator debugging and performance tuning methods.
- [pyasc Modules and Architecture](https://gitcode.com/cann/pyasc/blob/master/docs/architecture_introduction.md): Introduction to pyasc modules and system architecture.
- [Ascend C Python Programming API Development Guide](https://gitcode.com/cann/pyasc/blob/master/docs/developer_guide.md): How to develop Python programming APIs for Ascend C APIs.
- [pyasc Python Syntax Support](https://gitcode.com/cann/pyasc/blob/master/docs/python_syntax_support.md): Python syntax features supported and unsupported by pyasc.
- [API Docstring Generation Tool Guide](https://gitcode.com/cann/pyasc/blob/master/docs/API_docstring_generation_tool_guide.md): How to generate API documentation for this project.
- [PyAsc Operator Development Guide](https://gitcode.com/cann/pyasc/blob/master/docs/pyasc_op_develop_guide.md): Basic workflow for developing Ascend C operators with pyasc.

## 💻 Hardware and Software Compatibility

Hardware and software requirements for pyasc are as follows:

- Ascend products: [Atlas A2 training/inference products](https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html), [Atlas A3 training/inference products](https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)
- CPU architectures: `aarch64`/`x86_64`
- Operating system: Supported Linux distributions (see [Compatibility Query](https://www.hiascend.com/hardware/compatibility))
- Software dependencies:
  - `python` 3.9-3.12

Hardware platforms and required [CANN](https://www.hiascend.com/developer/download/community/result?module=cann) versions supported by each pyasc release are listed below:

<table style="width: 75%; margin: 0 auto;">
  <colgroup>
    <col style="width: 25%">
    <col style="width: 22%">
    <col style="width: 22%">
  </colgroup>
  <thead>
      <tr>
          <th>pyasc Community Version</th>
          <th>Supported CANN Version</th>
          <th>Supported Ascend Products</th>
      </tr>
  </thead>
  <tbody style="text-align: center">
      <tr>
          <td>v1.1.0, v1.1.1</td>
          <td>Community Edition <a href="https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.5.0.alpha001">8.5.0.alpha001</a> and later</td>
          <td><a href="https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html">Atlas A2 training/inference products</a> <br>
          <a href="https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html">Atlas A3 training/inference products</a></td>
      </tr>
      <tr>
          <td>v1.0.0</td>
          <td>Community Edition <a href="https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.5.0.alpha001">8.5.0.alpha001</a>, <a href="https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.5.0.alpha002">8.5.0.alpha002</a></td>
          <td><a href="https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html">Atlas A2 training/inference products</a> <br>
          <a href="https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html">Atlas A3 training/inference products</a></td>
      </tr>
  </tbody>
</table>

## 👥 Academic Contributors

- Prof. Tonghua Su's team and Prof. Tiantian Wang's team at Harbin Institute of Technology

## 📝 Related Information

- [Contribution Guide](https://gitcode.com/cann/pyasc/blob/master/CONTRIBUTING.md)
- [Security Statement](https://gitcode.com/cann/pyasc/blob/master/SECURITY.md)
- [License](https://gitcode.com/cann/pyasc/blob/master/LICENSE)
