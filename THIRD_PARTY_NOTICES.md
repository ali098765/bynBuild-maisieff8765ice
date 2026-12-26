# Third-party audio models and runtime

LiveBuddy OMEGA NEURAL CORE AI uses the following separately maintained projects and model weights:

- **GTCRN** model (`gtcrn_simple.onnx`): from Xiaobin-Rong/gtcrn. The upstream project is MIT-licensed. See https://github.com/Xiaobin-Rong/gtcrn and its LICENSE file.
- **DPDFNet2** model (`dpdfnet2.onnx`): from Ceva-IP/DPDFNet. The model repository declares Apache-2.0. See https://huggingface.co/Ceva-IP/DPDFNet and https://github.com/ceva-ip/DPDFNet.
- **Sherpa-ONNX** Android runtime: fetched from JitPack as `com.github.k2-fsa.sherpa-onnx:sherpa-onnx:v1.13.5`. See https://github.com/k2-fsa/sherpa-onnx.

The build workflow downloads the ONNX model files into `app/src/main/assets/` before compiling the APK. The models are not checked into this source archive.
