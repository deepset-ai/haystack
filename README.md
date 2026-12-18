# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                                       |    Stmts |     Miss |   Cover |   Missing |
|--------------------------------------------------------------------------- | -------: | -------: | ------: | --------: |
| haystack/\_\_init\_\_.py                                                   |       11 |        0 |    100% |           |
| haystack/components/\_\_init\_\_.py                                        |        0 |        0 |    100% |           |
| haystack/components/agents/\_\_init\_\_.py                                 |        5 |        0 |    100% |           |
| haystack/components/agents/agent.py                                        |      412 |        4 |     99% |222, 828, 1191-1192 |
| haystack/components/agents/state/\_\_init\_\_.py                           |        5 |        0 |    100% |           |
| haystack/components/agents/state/state.py                                  |       77 |        2 |     97% |    76, 80 |
| haystack/components/agents/state/state\_utils.py                           |       18 |        0 |    100% |           |
| haystack/components/agents/tool\_calling.py                                |      267 |        2 |     99% |   34, 675 |
| haystack/components/agents/utils.py                                        |      124 |        3 |     98% |84, 130, 301 |
| haystack/components/builders/\_\_init\_\_.py                               |        5 |        0 |    100% |           |
| haystack/components/builders/answer\_builder.py                            |      106 |        3 |     97% |281, 303, 315 |
| haystack/components/builders/chat\_prompt\_builder.py                      |      114 |        2 |     98% |  170, 258 |
| haystack/components/builders/prompt\_builder.py                            |       50 |        0 |    100% |           |
| haystack/components/caching/\_\_init\_\_.py                                |        5 |        0 |    100% |           |
| haystack/components/caching/cache\_checker.py                              |       68 |        1 |     99% |       129 |
| haystack/components/classifiers/\_\_init\_\_.py                            |        5 |        0 |    100% |           |
| haystack/components/classifiers/openai\_decisions\_document\_classifier.py |      124 |        0 |    100% |           |
| haystack/components/converters/\_\_init\_\_.py                             |        5 |        0 |    100% |           |
| haystack/components/converters/csv.py                                      |       89 |        4 |     96% |168-169, 204-205 |
| haystack/components/converters/docx.py                                     |      193 |        1 |     99% |       267 |
| haystack/components/converters/file\_to\_file\_content.py                  |       39 |        0 |    100% |           |
| haystack/components/converters/html.py                                     |       68 |        0 |    100% |           |
| haystack/components/converters/image/\_\_init\_\_.py                       |        5 |        0 |    100% |           |
| haystack/components/converters/image/document\_to\_image.py                |       51 |        0 |    100% |           |
| haystack/components/converters/image/file\_to\_document.py                 |       27 |        1 |     96% |        94 |
| haystack/components/converters/image/file\_to\_image.py                    |       53 |        0 |    100% |           |
| haystack/components/converters/image/image\_utils.py                       |      129 |        5 |     96% |76-80, 102, 107-108 |
| haystack/components/converters/image/pdf\_to\_image.py                     |       46 |        3 |     93% |   137-141 |
| haystack/components/converters/json.py                                     |       98 |       11 |     89% |251-252, 254-257, 261-262, 277-278, 309-311 |
| haystack/components/converters/markdown.py                                 |       86 |        9 |     90% |148-150, 156-162, 180, 201-206 |
| haystack/components/converters/msg.py                                      |       88 |        5 |     94% |94, 115, 177-179 |
| haystack/components/converters/multi\_file\_converter.py                   |       50 |        0 |    100% |           |
| haystack/components/converters/output\_adapter.py                          |       71 |        1 |     99% |       133 |
| haystack/components/converters/pdfminer.py                                 |      105 |        0 |    100% |           |
| haystack/components/converters/pptx.py                                     |      107 |        3 |     97% |121-122, 140 |
| haystack/components/converters/pypdf.py                                    |      103 |        6 |     94% |192, 209-211, 267-271 |
| haystack/components/converters/txt.py                                      |       34 |        3 |     91% |     88-92 |
| haystack/components/converters/utils.py                                    |       37 |        0 |    100% |           |
| haystack/components/converters/xlsx.py                                     |      149 |        4 |     97% |99, 179, 181, 204 |
| haystack/components/embedders/\_\_init\_\_.py                              |        5 |        0 |    100% |           |
| haystack/components/embedders/azure\_document\_embedder.py                 |       73 |        2 |     97% |  130, 133 |
| haystack/components/embedders/azure\_text\_embedder.py                     |       65 |        2 |     97% |  110, 113 |
| haystack/components/embedders/mock\_document\_embedder.py                  |       58 |        0 |    100% |           |
| haystack/components/embedders/mock\_text\_embedder.py                      |       50 |        0 |    100% |           |
| haystack/components/embedders/mock\_utils.py                               |       25 |        0 |    100% |           |
| haystack/components/embedders/openai\_document\_embedder.py                |      150 |       16 |     89% |193, 266, 288-289, 311, 317-323, 333-334, 386, 404 |
| haystack/components/embedders/openai\_text\_embedder.py                    |       75 |        9 |     88% |162, 229-231, 249-253 |
| haystack/components/embedders/types/\_\_init\_\_.py                        |        2 |        0 |    100% |           |
| haystack/components/embedders/types/protocol.py                            |        6 |        0 |    100% |           |
| haystack/components/evaluators/\_\_init\_\_.py                             |        5 |        0 |    100% |           |
| haystack/components/evaluators/answer\_exact\_match.py                     |       17 |        0 |    100% |           |
| haystack/components/evaluators/answer\_f1.py                               |       38 |        0 |    100% |           |
| haystack/components/evaluators/context\_relevance.py                       |       55 |        0 |    100% |           |
| haystack/components/evaluators/document\_map.py                            |       64 |        4 |     94% |87, 90-94, 160 |
| haystack/components/evaluators/document\_mrr.py                            |       57 |        4 |     93% |83, 86-90, 150 |
| haystack/components/evaluators/document\_ndcg.py                           |       75 |        0 |    100% |           |
| haystack/components/evaluators/document\_recall.py                         |       83 |        2 |     98% |   125-129 |
| haystack/components/evaluators/faithfulness.py                             |       62 |        0 |    100% |           |
| haystack/components/evaluators/llm\_evaluator.py                           |      173 |        0 |    100% |           |
| haystack/components/evaluators/sas\_evaluator.py                           |       64 |        4 |     94% |   190-200 |
| haystack/components/extractors/\_\_init\_\_.py                             |        5 |        0 |    100% |           |
| haystack/components/extractors/image/\_\_init\_\_.py                       |        5 |        0 |    100% |           |
| haystack/components/extractors/image/llm\_document\_content\_extractor.py  |      155 |        0 |    100% |           |
| haystack/components/extractors/llm\_metadata\_extractor.py                 |      168 |       12 |     93% |318-326, 341-349, 410, 472 |
| haystack/components/extractors/regex\_text\_extractor.py                   |       49 |        0 |    100% |           |
| haystack/components/fetchers/\_\_init\_\_.py                               |        5 |        0 |    100% |           |
| haystack/components/fetchers/link\_content.py                              |      202 |       17 |     92% |212-220, 288, 337-341, 426-430, 471 |
| haystack/components/generators/\_\_init\_\_.py                             |        5 |        0 |    100% |           |
| haystack/components/generators/chat/\_\_init\_\_.py                        |        5 |        0 |    100% |           |
| haystack/components/generators/chat/\_rate\_limit\_headers.py              |       47 |        1 |     98% |        64 |
| haystack/components/generators/chat/azure.py                               |       88 |        3 |     97% |223, 380, 383 |
| haystack/components/generators/chat/azure\_responses.py                    |       51 |        1 |     98% |       294 |
| haystack/components/generators/chat/fallback.py                            |      114 |        0 |    100% |           |
| haystack/components/generators/chat/llm.py                                 |       40 |        1 |     98% |       123 |
| haystack/components/generators/chat/mock.py                                |      179 |        0 |    100% |           |
| haystack/components/generators/chat/openai.py                              |      259 |        3 |     99% |487, 775, 877 |
| haystack/components/generators/chat/openai\_responses.py                   |      454 |       25 |     94% |318, 443, 523, 540, 575, 600, 653-662, 752, 768-777, 793, 1017-1018, 1057, 1151, 1174, 1193 |
| haystack/components/generators/chat/types/\_\_init\_\_.py                  |        2 |        0 |    100% |           |
| haystack/components/generators/chat/types/protocol.py                      |        4 |        0 |    100% |           |
| haystack/components/generators/openai\_image\_generator.py                 |       82 |        0 |    100% |           |
| haystack/components/generators/utils.py                                    |       98 |        9 |     91% |69, 83, 129, 162-163, 198, 218, 220, 222 |
| haystack/components/joiners/\_\_init\_\_.py                                |        5 |        0 |    100% |           |
| haystack/components/joiners/answer\_joiner.py                              |       57 |        1 |     98% |       164 |
| haystack/components/joiners/branch.py                                      |       21 |        0 |    100% |           |
| haystack/components/joiners/document\_joiner.py                            |      131 |        0 |    100% |           |
| haystack/components/joiners/list\_joiner.py                                |       25 |        0 |    100% |           |
| haystack/components/joiners/string\_joiner.py                              |        8 |        0 |    100% |           |
| haystack/components/preprocessors/\_\_init\_\_.py                          |        5 |        0 |    100% |           |
| haystack/components/preprocessors/\_page\_numbers.py                       |        9 |        1 |     89% |        29 |
| haystack/components/preprocessors/csv\_document\_cleaner.py                |       65 |        0 |    100% |           |
| haystack/components/preprocessors/csv\_document\_splitter.py               |      108 |        4 |     96% |130, 133, 144-148 |
| haystack/components/preprocessors/document\_cleaner.py                     |      134 |        1 |     99% |       109 |
| haystack/components/preprocessors/document\_preprocessor.py                |       51 |        2 |     96% |  189, 229 |
| haystack/components/preprocessors/document\_splitter.py                    |      291 |        1 |     99% |       217 |
| haystack/components/preprocessors/embedding\_based\_document\_splitter.py  |      231 |       11 |     95% |302-303, 434, 486-498, 533, 602-603 |
| haystack/components/preprocessors/hierarchical\_document\_splitter.py      |       70 |        0 |    100% |           |
| haystack/components/preprocessors/markdown\_header\_splitter.py            |      184 |        6 |     97% |297-298, 313-314, 378, 446 |
| haystack/components/preprocessors/python\_code\_splitter.py                |      322 |       14 |     96% |153, 170, 198, 205, 303, 331-333, 445-447, 449, 562, 642 |
| haystack/components/preprocessors/recursive\_splitter.py                   |      283 |        2 |     99% |  309, 497 |
| haystack/components/preprocessors/sentence\_tokenizer.py                   |       97 |        2 |     98% |   100-101 |
| haystack/components/preprocessors/text\_cleaner.py                         |       31 |        0 |    100% |           |
| haystack/components/query/\_\_init\_\_.py                                  |        5 |        0 |    100% |           |
| haystack/components/query/query\_expander.py                               |      142 |       10 |     93% |300-301, 307, 317-322, 329-335, 346-354 |
| haystack/components/rankers/\_\_init\_\_.py                                |        5 |        0 |    100% |           |
| haystack/components/rankers/llm\_ranker.py                                 |      154 |        3 |     98% |344, 406, 415 |
| haystack/components/rankers/lost\_in\_the\_middle.py                       |       43 |        2 |     95% |   88, 122 |
| haystack/components/rankers/max\_sim.py                                    |       49 |        0 |    100% |           |
| haystack/components/rankers/meta\_field.py                                 |      124 |        0 |    100% |           |
| haystack/components/rankers/meta\_field\_grouping\_ranker.py               |       39 |        0 |    100% |           |
| haystack/components/retrievers/\_\_init\_\_.py                             |        5 |        0 |    100% |           |
| haystack/components/retrievers/auto\_merging\_retriever.py                 |       97 |        0 |    100% |           |
| haystack/components/retrievers/filter\_retriever.py                        |       31 |        1 |     97% |        56 |
| haystack/components/retrievers/in\_memory/\_\_init\_\_.py                  |        5 |        0 |    100% |           |
| haystack/components/retrievers/in\_memory/bm25\_retriever.py               |       48 |        0 |    100% |           |
| haystack/components/retrievers/in\_memory/embedding\_retriever.py          |       53 |        0 |    100% |           |
| haystack/components/retrievers/multi\_query\_embedding\_retriever.py       |       85 |        2 |     98% |  206, 225 |
| haystack/components/retrievers/multi\_query\_text\_retriever.py            |       75 |        3 |     96% |128, 182, 197 |
| haystack/components/retrievers/multi\_retriever.py                         |      135 |        1 |     99% |       169 |
| haystack/components/retrievers/sentence\_window\_retriever.py              |      112 |        1 |     99% |       139 |
| haystack/components/retrievers/text\_embedding\_retriever.py               |       53 |        0 |    100% |           |
| haystack/components/retrievers/types/\_\_init\_\_.py                       |        2 |        0 |    100% |           |
| haystack/components/retrievers/types/protocol.py                           |        5 |        0 |    100% |           |
| haystack/components/routers/\_\_init\_\_.py                                |        5 |        0 |    100% |           |
| haystack/components/routers/conditional\_router.py                         |      182 |        8 |     96% |488-489, 525, 543, 585, 603, 613, 625 |
| haystack/components/routers/document\_length\_router.py                    |       15 |        0 |    100% |           |
| haystack/components/routers/document\_type\_router.py                      |       48 |        0 |    100% |           |
| haystack/components/routers/file\_type\_router.py                          |       78 |        6 |     92% |   197-202 |
| haystack/components/routers/llm\_messages\_router.py                       |       92 |        1 |     99% |       204 |
| haystack/components/routers/metadata\_router.py                            |       38 |        0 |    100% |           |
| haystack/components/routers/openai\_decisions\_image\_router.py            |      101 |        0 |    100% |           |
| haystack/components/routers/openai\_decisions\_text\_router.py             |       84 |        0 |    100% |           |
| haystack/components/samplers/\_\_init\_\_.py                               |        5 |        0 |    100% |           |
| haystack/components/samplers/top\_p.py                                     |       67 |        0 |    100% |           |
| haystack/components/validators/\_\_init\_\_.py                             |        5 |        0 |    100% |           |
| haystack/components/validators/json\_schema.py                             |       79 |        6 |     92% |23-24, 146, 148, 163, 268 |
| haystack/components/writers/\_\_init\_\_.py                                |        5 |        0 |    100% |           |
| haystack/components/writers/document\_writer.py                            |       37 |        0 |    100% |           |
| haystack/core/\_\_init\_\_.py                                              |        2 |        0 |    100% |           |
| haystack/core/component/\_\_init\_\_.py                                    |        3 |        0 |    100% |           |
| haystack/core/component/component.py                                       |      179 |        1 |     99% |       346 |
| haystack/core/component/sockets.py                                         |       32 |        4 |     88% |81, 116-123 |
| haystack/core/component/types.py                                           |       42 |        3 |     93% |     88-90 |
| haystack/core/errors.py                                                    |       72 |       10 |     86% |60-67, 127, 142-144, 151-153, 166 |
| haystack/core/pipeline/\_\_init\_\_.py                                     |        2 |        0 |    100% |           |
| haystack/core/pipeline/base.py                                             |      663 |       30 |     95% |290-291, 295, 510, 730, 767-777, 967, 1035, 1635, 1802, 1806, 1863-1869, 1881-1889 |
| haystack/core/pipeline/breakpoint.py                                       |      110 |       11 |     90% |52, 71, 90, 98, 125-130, 198 |
| haystack/core/pipeline/component\_checks.py                                |       66 |        0 |    100% |           |
| haystack/core/pipeline/descriptions.py                                     |        6 |        0 |    100% |           |
| haystack/core/pipeline/draw.py                                             |      193 |       15 |     92% |148, 151, 154, 156, 164, 168-175, 302, 312 |
| haystack/core/pipeline/pipeline.py                                         |      332 |       11 |     97% |174, 181, 432, 575, 610, 974-978, 982, 1016, 1092 |
| haystack/core/pipeline/utils.py                                            |       74 |        1 |     99% |       215 |
| haystack/core/serialization.py                                             |      129 |        6 |     95% |76, 100, 247, 334, 350-351 |
| haystack/core/serialization\_security.py                                   |      147 |        0 |    100% |           |
| haystack/core/super\_component/\_\_init\_\_.py                             |        2 |        0 |    100% |           |
| haystack/core/super\_component/super\_component.py                         |      195 |        7 |     96% |67, 199, 212, 250, 304, 346, 599 |
| haystack/core/super\_component/utils.py                                    |       95 |        4 |     96% |77, 112, 124, 181 |
| haystack/core/type\_utils.py                                               |      189 |        6 |     97% |94, 96, 101, 176, 236, 331 |
| haystack/dataclasses/\_\_init\_\_.py                                       |        5 |        0 |    100% |           |
| haystack/dataclasses/answer.py                                             |       57 |        0 |    100% |           |
| haystack/dataclasses/breakpoints.py                                        |       39 |        0 |    100% |           |
| haystack/dataclasses/byte\_stream.py                                       |       39 |        0 |    100% |           |
| haystack/dataclasses/chat\_message.py                                      |      386 |        0 |    100% |           |
| haystack/dataclasses/document.py                                           |      128 |        2 |     98% |    89, 91 |
| haystack/dataclasses/file\_content.py                                      |       68 |        0 |    100% |           |
| haystack/dataclasses/image\_content.py                                     |       88 |        2 |     98% |   102-106 |
| haystack/dataclasses/skill\_info.py                                        |        3 |        0 |    100% |           |
| haystack/dataclasses/sparse\_embedding.py                                  |       14 |        0 |    100% |           |
| haystack/dataclasses/streaming\_chunk.py                                   |       81 |        1 |     99% |       182 |
| haystack/document\_stores/\_\_init\_\_.py                                  |        0 |        0 |    100% |           |
| haystack/document\_stores/errors/\_\_init\_\_.py                           |        2 |        0 |    100% |           |
| haystack/document\_stores/errors/errors.py                                 |        6 |        0 |    100% |           |
| haystack/document\_stores/in\_memory/\_\_init\_\_.py                       |        5 |        0 |    100% |           |
| haystack/document\_stores/in\_memory/document\_store.py                    |      482 |       15 |     97% |519-520, 531, 638, 722, 775, 777, 805-806, 866, 1011, 1013, 1031, 1036-1037 |
| haystack/document\_stores/types/\_\_init\_\_.py                            |        4 |        0 |    100% |           |
| haystack/document\_stores/types/filter\_policy.py                          |       70 |       10 |     86% |27, 40-41, 203, 211-217, 263-268, 272-278 |
| haystack/document\_stores/types/policy.py                                  |        6 |        0 |    100% |           |
| haystack/document\_stores/types/protocol.py                                |       11 |        0 |    100% |           |
| haystack/errors.py                                                         |        2 |        0 |    100% |           |
| haystack/evaluation/\_\_init\_\_.py                                        |        5 |        0 |    100% |           |
| haystack/evaluation/eval\_run\_result.py                                   |      139 |       15 |     89% |90, 107-112, 127-128, 132, 135, 213, 216, 231, 242 |
| haystack/hooks/\_\_init\_\_.py                                             |        5 |        0 |    100% |           |
| haystack/hooks/backup\_answer/\_\_init\_\_.py                              |        5 |        0 |    100% |           |
| haystack/hooks/backup\_answer/hooks.py                                     |       99 |        1 |     99% |       176 |
| haystack/hooks/budget/\_\_init\_\_.py                                      |        5 |        0 |    100% |           |
| haystack/hooks/budget/hooks.py                                             |      108 |        1 |     99% |       254 |
| haystack/hooks/compaction/\_\_init\_\_.py                                  |        5 |        0 |    100% |           |
| haystack/hooks/compaction/hooks.py                                         |      111 |        1 |     99% |       296 |
| haystack/hooks/compaction/sliding\_window.py                               |       82 |        0 |    100% |           |
| haystack/hooks/compaction/summarization.py                                 |      175 |       13 |     93% |92, 483-487, 491-492, 496-500 |
| haystack/hooks/compaction/tool\_result\_offloading.py                      |       52 |        1 |     98% |       165 |
| haystack/hooks/compaction/tool\_result\_pruning.py                         |       36 |        0 |    100% |           |
| haystack/hooks/compaction/types/\_\_init\_\_.py                            |        2 |        0 |    100% |           |
| haystack/hooks/compaction/types/protocol.py                                |       12 |        0 |    100% |           |
| haystack/hooks/compaction/utils.py                                         |       73 |        0 |    100% |           |
| haystack/hooks/from\_function.py                                           |       45 |        0 |    100% |           |
| haystack/hooks/human\_in\_the\_loop/\_\_init\_\_.py                        |        5 |        0 |    100% |           |
| haystack/hooks/human\_in\_the\_loop/dataclasses.py                         |       16 |        0 |    100% |           |
| haystack/hooks/human\_in\_the\_loop/hooks.py                               |       30 |        1 |     97% |       117 |
| haystack/hooks/human\_in\_the\_loop/policies.py                            |       18 |        0 |    100% |           |
| haystack/hooks/human\_in\_the\_loop/strategies.py                          |      189 |        5 |     97% |340, 388, 432, 501, 694 |
| haystack/hooks/human\_in\_the\_loop/types/\_\_init\_\_.py                  |        2 |        0 |    100% |           |
| haystack/hooks/human\_in\_the\_loop/types/protocol.py                      |       25 |        0 |    100% |           |
| haystack/hooks/human\_in\_the\_loop/user\_interfaces.py                    |      107 |        1 |     99% |        90 |
| haystack/hooks/invocation.py                                               |       42 |        0 |    100% |           |
| haystack/hooks/prompt\_injection/\_\_init\_\_.py                           |        5 |        0 |    100% |           |
| haystack/hooks/prompt\_injection/hooks.py                                  |      139 |        4 |     97% |43, 235-236, 340 |
| haystack/hooks/prompt\_injection/types/\_\_init\_\_.py                     |        2 |        0 |    100% |           |
| haystack/hooks/prompt\_injection/types/protocol.py                         |       11 |        2 |     82% |    53, 58 |
| haystack/hooks/prompt\_injection/utils.py                                  |       40 |        0 |    100% |           |
| haystack/hooks/protocol.py                                                 |       15 |        0 |    100% |           |
| haystack/hooks/structured\_output/\_\_init\_\_.py                          |        5 |        0 |    100% |           |
| haystack/hooks/structured\_output/hooks.py                                 |      101 |        1 |     99% |       184 |
| haystack/hooks/tool\_result\_offloading/\_\_init\_\_.py                    |        5 |        0 |    100% |           |
| haystack/hooks/tool\_result\_offloading/hooks.py                           |       78 |        2 |     97% |  185, 256 |
| haystack/hooks/tool\_result\_offloading/policies.py                        |       17 |        0 |    100% |           |
| haystack/hooks/tool\_result\_offloading/stores.py                          |       34 |        0 |    100% |           |
| haystack/hooks/tool\_result\_offloading/types/\_\_init\_\_.py              |        2 |        0 |    100% |           |
| haystack/hooks/tool\_result\_offloading/types/protocol.py                  |       19 |        2 |     89% |    56, 61 |
| haystack/hooks/tool\_result\_offloading/utils.py                           |       62 |        0 |    100% |           |
| haystack/hooks/utils.py                                                    |       53 |        0 |    100% |           |
| haystack/lazy\_imports.py                                                  |       13 |        0 |    100% |           |
| haystack/logging.py                                                        |      191 |        6 |     97% |268-269, 363-364, 457-459 |
| haystack/marshal/\_\_init\_\_.py                                           |        5 |        0 |    100% |           |
| haystack/marshal/protocol.py                                               |        4 |        0 |    100% |           |
| haystack/marshal/yaml.py                                                   |       21 |        1 |     95% |        42 |
| haystack/skill\_stores/\_\_init\_\_.py                                     |        0 |        0 |    100% |           |
| haystack/skill\_stores/file\_system/\_\_init\_\_.py                        |        5 |        0 |    100% |           |
| haystack/skill\_stores/file\_system/skill\_store.py                        |      106 |        2 |     98% |  108, 142 |
| haystack/skill\_stores/types/\_\_init\_\_.py                               |        2 |        0 |    100% |           |
| haystack/skill\_stores/types/protocol.py                                   |       11 |        0 |    100% |           |
| haystack/telemetry/\_\_init\_\_.py                                         |        1 |        0 |    100% |           |
| haystack/telemetry/\_environment.py                                        |       25 |        0 |    100% |           |
| haystack/telemetry/\_telemetry.py                                          |       95 |       10 |     89% |86-92, 131-132, 205 |
| haystack/token\_counters/\_\_init\_\_.py                                   |        5 |        0 |    100% |           |
| haystack/token\_counters/approximate\_counter.py                           |       21 |        0 |    100% |           |
| haystack/token\_counters/openai\_counter.py                                |       50 |        1 |     98% |       111 |
| haystack/token\_counters/tiktoken\_counter.py                              |       28 |        0 |    100% |           |
| haystack/token\_counters/types/\_\_init\_\_.py                             |        2 |        0 |    100% |           |
| haystack/token\_counters/types/protocol.py                                 |       10 |        0 |    100% |           |
| haystack/token\_counters/utils.py                                          |       49 |        0 |    100% |           |
| haystack/tools/\_\_init\_\_.py                                             |       10 |        0 |    100% |           |
| haystack/tools/agent\_tool.py                                              |       55 |        0 |    100% |           |
| haystack/tools/component\_tool.py                                          |      125 |        3 |     98% |413-414, 458 |
| haystack/tools/errors.py                                                   |        6 |        0 |    100% |           |
| haystack/tools/from\_function.py                                           |       70 |        0 |    100% |           |
| haystack/tools/parameters\_schema\_utils.py                                |      131 |        5 |     96% |122, 162-163, 225-228 |
| haystack/tools/pipeline\_tool.py                                           |       30 |        2 |     93% |  240, 243 |
| haystack/tools/searchable\_toolset.py                                      |      131 |        0 |    100% |           |
| haystack/tools/serde\_utils.py                                             |       43 |        3 |     93% |33, 35, 57 |
| haystack/tools/skills/\_\_init\_\_.py                                      |        2 |        0 |    100% |           |
| haystack/tools/skills/skill\_toolset.py                                    |       64 |        0 |    100% |           |
| haystack/tools/tool.py                                                     |      154 |        4 |     97% |173, 196, 234, 367 |
| haystack/tools/tool\_types.py                                              |        5 |        0 |    100% |           |
| haystack/tools/toolset.py                                                  |       46 |        3 |     93% |101, 157, 211 |
| haystack/tools/utils.py                                                    |       53 |        0 |    100% |           |
| haystack/tracing/\_\_init\_\_.py                                           |        1 |        0 |    100% |           |
| haystack/tracing/logging\_tracer.py                                        |       36 |        0 |    100% |           |
| haystack/tracing/tracer.py                                                 |       54 |        4 |     93% |28, 74, 94, 103 |
| haystack/tracing/utils.py                                                  |       26 |        0 |    100% |           |
| haystack/utils/\_\_init\_\_.py                                             |        5 |        0 |    100% |           |
| haystack/utils/async\_utils.py                                             |       26 |        0 |    100% |           |
| haystack/utils/auth.py                                                     |      105 |        6 |     94% |22, 116, 124, 128, 133, 161 |
| haystack/utils/azure.py                                                    |        6 |        2 |     67% |     15-16 |
| haystack/utils/base\_serialization.py                                      |      155 |        9 |     94% |213-216, 240, 251, 381-385 |
| haystack/utils/callable\_serialization.py                                  |       69 |       10 |     86% |38-39, 60, 64, 121-123, 133, 144, 175 |
| haystack/utils/dataclasses.py                                              |       22 |        0 |    100% |           |
| haystack/utils/deserialization.py                                          |       18 |        1 |     94% |        54 |
| haystack/utils/device.py                                                   |      216 |       17 |     92% |237-239, 325-327, 364, 403, 456, 477, 493, 521-524, 548-549 |
| haystack/utils/experimental.py                                             |       14 |        0 |    100% |           |
| haystack/utils/filters.py                                                  |      167 |        0 |    100% |           |
| haystack/utils/hf.py                                                       |       62 |       15 |     76% |23-31, 40-51 |
| haystack/utils/http\_client.py                                             |       14 |        0 |    100% |           |
| haystack/utils/jinja2\_chat\_extension.py                                  |      146 |        1 |     99% |       405 |
| haystack/utils/jinja2\_extensions.py                                       |       51 |        0 |    100% |           |
| haystack/utils/jinja2\_sandbox.py                                          |       16 |        0 |    100% |           |
| haystack/utils/jupyter.py                                                  |        9 |        3 |     67% |     15-17 |
| haystack/utils/misc.py                                                     |      112 |        5 |     96% |73-74, 153-156 |
| haystack/utils/progress.py                                                 |        8 |        0 |    100% |           |
| haystack/utils/requests\_utils.py                                          |       33 |        0 |    100% |           |
| haystack/utils/type\_serialization.py                                      |      144 |        6 |     96% |106, 108, 260-261, 269, 285 |
| haystack/utils/url\_validation.py                                          |        4 |        0 |    100% |           |
| haystack/version.py                                                        |        5 |        2 |     60% |      9-10 |
| **TOTAL**                                                                  | **19587** |  **587** | **97%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/deepset-ai/haystack/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/deepset-ai/haystack/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fdeepset-ai%2Fhaystack%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.