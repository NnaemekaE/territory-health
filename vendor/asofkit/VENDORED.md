# Vendored copy of asofkit

- Source repository: `backcast`
- Tag: `asofkit-v0.1.0`
- Tag commit SHA: `ca9af030d4763afa618c1db8c850ea2cb0f08f73`
- Extracted with: `git -C backcast archive asofkit-v0.1.0 packages/asofkit | tar -x`
- The code is unmodified. This file is the only addition.

territory-health depends on it as a uv path dependency (`[tool.uv.sources]` in
`pyproject.toml`). Do not edit files under `vendor/asofkit`. To upgrade, extract a newer tag
the same way and replace the whole directory. `tests/test_vendored.py` checks every file
against the sha256 list below.

## sha256 of every vendored file

```
2777fdb3a53aa5eef8898e6e2c58f6cf317f87d3659898e9f22ffb0cf353e8e8  ./LICENSE
6d67286010cd939323bfa8c4b3a6c1015d92c1503ebecd08ae9d21739e89a9f3  ./README.md
d836350daabb69772772bc79210b79af7cb66f35200a53f9ebba09625542a184  ./pyproject.toml
f5e1272d3f5f8852d2eac1ab0f5c52c085a68352a46d2765d28aef967fff583d  ./src/asofkit/__init__.py
bb840e1681e01635055538812dcc14065b69ca250d1fd3e565728fdbaa996995  ./src/asofkit/cache.py
0e1fcb7d719809c8f649244e8bc06edfc5dc0a05e9a26ecc4f2ff8dbfbb6c9f2  ./src/asofkit/canary.py
c46dd4e86fb3bf248ac473742c17b082268483065bce89874887ccdeb9a5f80e  ./src/asofkit/companyfacts.py
853f0f5b9b2167781ae218b4e0f618ef63f8ed37402b87b93c2371f23b2ff666  ./src/asofkit/edgar.py
ed1339e16850791d9d3dd9dbcd388a798d5fe236d3bec04d21dc1f78fdb44471  ./src/asofkit/form8k.py
a53b15e4c5066d228c6bc6b430310663b350cd458049ab5b26fa99e8ce88d37a  ./src/asofkit/pipeline.py
85944677f409794f0520af748b07529365a1f02732efcecf404aafc41feb18fe  ./src/asofkit/ratelimit.py
1ec1cf0e6cced2be2edf683850371a56ce79f9732c4d541e369e0beec792796b  ./src/asofkit/schemas.py
b47cb49b29709b4a458a02f7f0d95e5c680de3809493981fad9bf04034745d91  ./src/asofkit/store.py
4cdc6fa7c6e67f24b0ebf9c4db2b0632b95362a3e196eb350f1f4fe4aef3f66b  ./src/asofkit/submissions.py
8f9518366a7a1eb1d5fad00620f92e0f24dd89feb786c34223eb4d83604d7ff4  ./src/asofkit/timeutil.py
6f6083c6248faa9b33ef8f84005d6e9de05f9ec028f0b0bab59bc386a68e4b8d  ./tests/conftest.py
3d613218b1769ecb73751460ba4a13f11e75bfa27c3bc12979b305ffa81e324e  ./tests/fixtures/README.md
e29cb2dae2c2fb70bc6538ca5277edad45ad79b575171324a96d3731fd9ad284  ./tests/fixtures/companyfacts_CIK0000080424_trimmed.json
82c7fe3ca9887266c845b54ddad5827d65ea36212efa05b1d2018ca295e7c383  ./tests/fixtures/submissions_CIK0000077476_trimmed.json
7c58414dbebbc12d2facfa15a977885484da58e90141ca983f2f9954c90ddfba  ./tests/fixtures/submissions_CIK0000080424_trimmed.json
8fd3cca87fecba0b210cb5e3a356aab71362af8b4297eac7434e2ff59be169e6  ./tests/fixtures/submissions_page_CIK0000080424-001_trimmed.json
1f51d752ccfdc6b5e6673a4cdf453916f2808c1982c1c647f2e4fc7ebd6def72  ./tests/test_canary.py
c5e9af38e2afa7afeaf90ac0f6212633b22c8af85f31b14a7ed898bce2955e74  ./tests/test_companyfacts.py
5d0fe5134b62d87f2591fefa69c956f9dcb71317b344e92fc86e30394579c8a8  ./tests/test_edgar_client.py
11a31de4cd831a64b1f4696cbc81cc6309e3ecd6266efe274dae3749353179a3  ./tests/test_pipeline.py
164ddc3809347f1717da3e62b9e3e5e4485d2d05b96563f93c36953ec7f0aacc  ./tests/test_ratelimit.py
943be9282a1edc99f760f408e948feb12eb10a03cae0deac607ff64e55d272bb  ./tests/test_store.py
beb2335bfe3bcbadd81a1544d2de350fa0b1678f6eec00aa7863b7fa321a1a17  ./tests/test_store_property.py
4caa040997c07bd586bd43d374f27f6768e69024eb06ab65135241ce10eae05f  ./tests/test_submissions.py
267b40848caffa0bfeb2b33f7b1cab308c05a860fab35f291eb1c6ac1ab96c32  ./tests/test_timeutil.py
```
