## About
Code for "Probing for Reading Times".

## Environment
```
# Python 3.11.6
pip install -r requirements.txt
```

## Data
### Provo
Download Provo from the [Open Science Framework](https://osf.io/sjefs) into `data/provo`

Preprocess:

`python preprocessing/preprocess_provo.py --fdir data/provo`

------
#### Scoring

| Model shorthand | Model name                 |
|-----------------|----------------------------|
| mgpt            | ai-forever/mGPT            |
| gpt2            | openai-community/gpt2      |
| turkish_gpt2    | ytu-ce-cosmos/turkish-gpt2 |

Compute surprisal scores and embeddings: 

`python scoring/score_embed.py --input data/provo/provo_text --out_surp data/<model_shorthand>/provo_scored.csv --out_emb data/<model_shorthand>/provo_embed --model <model_name>`

Compute information value:

`python scoring/score_infovalue.py --input data/provo/provo_text --output data/infoval/provo_k50_seed0_newtokens3_<model_shorthand>.csv --model_name <model_name> --k 50`

Compute logit lens: 

`python scoring/score_logitlens.py --input provo_text --out data/<model_shorthand>/provo_logitlens.csv --model <model_name>`

------

Convert to word level with `preprocessing/tok2w_provo.py`

Tune with `tune_reg.py`

Cross-validate with `provo_crossval.py`

### MECO
Download MECO from [https://github.com/rycolab/context-reading-time/tree/main/merged_data_no_zero](https://github.com/rycolab/context-reading-time/tree/main/merged_data_no_zero)

Download the [plaintext version](https://polybox.ethz.ch/index.php/s/adLycpZdgfE2T4Z) of MECO

Score with `score_embed.py`

Compute information value with `score_infovalue.py` and logit lens with `score_logitlens.py`

Convert to word level with `tok2w_meco.py`

Tune with `tune_meco.py`

Cross-validate with `meco_crossval.py`

### Hyperparameters
Tuning hyperparameters for all settings can be found [here](https://polybox.ethz.ch/index.php/s/KNyKBtJtfJpjFYb)

## Note
Stay tuned for recommended folder names and a generally tidier version of the code.

## Citation
```
@inproceedings{tsipidi-etal-2026-probing,
    title = "Probing for Reading Times",
    author = "Tsipidi, Eleftheria  and
      Kiegeland, Samuel  and
      Re, Francesco Ignazio  and
      Xu, Tianyang  and
      Giulianelli, Mario  and
      Stanczak, Karolina  and
      Cotterell, Ryan",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.575/",
    doi = "10.18653/v1/2026.acl-long.575",
    pages = "12618--12642",
    ISBN = "979-8-89176-390-6"
}
```
