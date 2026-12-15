# Tested environments

Display replay used Linux, Python 3.13.9, the versions in [requirements-figures.txt](../code/build/requirements-figures.txt), the Agg backend, bundled DejaVu Sans and Poppler 20.11.0. The [render record](../build/render_environment.json) pins the font hash. Use a new cache. The PDF comparison is sensitive to font and library changes.

Model import and CPU checks used a separate Linux environment with Python 3.10.19, PyTorch 2.7.1+cu118, NumPy 2.2.6, h5py 3.15.1, fair-esm 2.0.0, PyYAML 6.0.3, Biopython 1.86, SciPy 1.15.2, scikit-learn 1.7.2, pandas 2.3.3, tqdm 4.67.1 einops 0.8.2, peft 0.18.1, transformers 5.2.0, safetensors 0.7.0 and pytorch-crf 0.7.2. Choose an appropriate PyTorch build for the target host. This list records the tested dependencies. The model code and display scripts do not require the same Python environment.

Run the following from the unmodified source root, using two separate processes for the two import paths.

~~~sh
PYTHONPATH=code python -B -c "import ss_prediction.data.ss_mapping, ss_prediction.models.ss_model"
PYTHONPATH=code/evaluation/native python -B -c "import ss_prediction.evaluate"
~~~

A matching local ESM-2 650M backbone and its contact regression parameters are required for benchmark inference. See the data guide before attempting to evaluate any model.
