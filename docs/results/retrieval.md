# Retrieval evaluation

300 held-out questions, 6,761 passages, embeddings `minishlab/potion-retrieval-32M`.
Index built in 8.5s on CPU.

| retriever | company filter | hit@1 | hit@5 | hit@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| keyword | no | 0.650 | 0.813 | 0.863 | 0.722 | 11.0 |
| keyword | yes | 0.753 | 0.930 | 0.967 | 0.833 | 11.0 |
| vector | no | 0.537 | 0.770 | 0.820 | 0.637 | 12.0 |
| vector | yes | 0.673 | 0.913 | 0.943 | 0.777 | 129.3 |
| hybrid | no | 0.627 | 0.807 | 0.873 | 0.704 | 23.3 |
| hybrid | yes | 0.733 | 0.933 | 0.953 | 0.816 | 142.3 |
