# Preliminary review of 40 held-out error candidates

These are **AI-assisted reading judgments**, not confirmed human annotations. The `human_note` cells in the [source candidate file](../Source/results/full_20261124T081245844929Z/final_test/error_review_candidates.csv) remain blank for a human reviewer. All 40 reviews come from seed 2028 of the one-time held-out evaluation. The binary codes below are 0 = negative, 1 = positive; `L` is the original full-grid LSTM and `B` is KLUE BERT. At least one model disagrees with the rating-derived label in every row.

Categories are exclusive for this preliminary count: **model error** means the wording gives a reasonably clear sentiment matching the corpus label; **ambiguous** means the text alone does not settle a film-sentiment judgment; **possible rating-label mismatch** means the most obvious textual cue points opposite the rating label, while sarcasm or other context remains possible. These are interpretive judgments, not ground truth about the author's intent.

| # | Review ID | Gold / L / B | Preliminary category | Reason from the Korean text |
| ---: | ---: | --- | --- | --- |
| 1 | 9497439 | 1 / 1 / 0 | Model error | Says the low rating is unwarranted; this is favorable despite an anecdote. |
| 2 | 10145811 | 1 / 0 / 1 | Model error | Says Snow White remains in the writer's heart; affectionate praise. |
| 3 | 8812778 | 1 / 0 / 0 | Model error | Defends the film against people calling it boring. |
| 4 | 3528559 | 1 / 0 / 0 | Ambiguous | An unfinished observation about Leslie Nielsen appearing early; no clear judgment. |
| 5 | 8024978 | 0 / 1 / 0 | Model error | “실소를 금치 못한다” conveys a derisive or wry laugh. |
| 6 | 7672936 | 1 / 1 / 0 | Model error | “쵝오” is colloquial “best.” |
| 7 | 5381646 | 0 / 1 / 0 | Model error | Says the film lacks a strong catharsis. |
| 8 | 9735195 | 1 / 0 / 1 | Model error | Explains the dated twist, then praises the actors and says everything is good. |
| 9 | 5180864 | 1 / 1 / 0 | Model error | “나름 괜찮더라” is favorable despite the low-budget caveat. |
| 10 | 5897806 | 0 / 1 / 0 | Possible rating-label mismatch | “진짜.ㅋㅋㅋㅋㅋ” can read as amused approval despite label 0; laughter may also be mocking. |
| 11 | 8652759 | 0 / 1 / 0 | Model error | Complains about dubbing, lost immersion, and stopping after three minutes. |
| 12 | 8113904 | 1 / 0 / 1 | Model error | Praises Abbas's sustained storytelling as crossing nationality. |
| 13 | 6931983 | 0 / 1 / 0 | Model error | Strongly criticizes the plot's moral framing and ending. |
| 14 | 8538913 | 0 / 1 / 0 | Model error | “변죽만 울리다 말았네” says the film failed to deliver. |
| 15 | 10033961 | 1 / 0 / 1 | Model error | “긴장감 진짜 지리네요” uses colloquial praise for the tension. |
| 16 | 10148055 | 0 / 1 / 0 | Model error | Explicitly gives one point because the translated title is objectionable. |
| 17 | 1320638 | 0 / 1 / 0 | Ambiguous | “뷁” alone is too context-poor to establish a film judgment. |
| 18 | 8868464 | 1 / 0 / 0 | Ambiguous | Says the film is not bad but wonders why it never airs on TV; weak mixed signal. |
| 19 | 7961750 | 1 / 0 / 0 | Model error | Calls Jamie Foxx funny; “심각해” here can intensify the reaction. |
| 20 | 9044898 | 0 / 1 / 1 | Model error | “퍽이나 재밌을까?” is sarcasm; says ratings misled the writer. |
| 21 | 1916038 | 0 / 0 / 1 | Possible rating-label mismatch | “너무 웃겨 ㅎㅎ” reads positively, but the complaint about nudity could justify the low rating. |
| 22 | 7084592 | 1 / 0 / 0 | Ambiguous | Childhood rental anecdote focuses on the video-store clerk, not film quality. |
| 23 | 9017881 | 0 / 1 / 0 | Model error | Rejects another person's claim that this is a great or commercially successful film. |
| 24 | 9081974 | 1 / 1 / 0 | Model error | “내인생최고의 영화” explicitly calls it the writer's best film. |
| 25 | 9297476 | 1 / 0 / 1 | Model error | Starts with slow pacing, then says the second half becomes interesting. |
| 26 | 3167520 | 0 / 1 / 1 | Model error | “덕분에 가볍게 잘 잤습니다” is a sarcastic boredom complaint. |
| 27 | 4705828 | 0 / 1 / 0 | Model error | Questions the high rating while describing a troubling plot. |
| 28 | 8748879 | 1 / 1 / 0 | Ambiguous | “너만 있으면 돼” expresses attachment to someone, but film sentiment is unclear. |
| 29 | 440179 | 1 / 0 / 1 | Model error | Recommends the film to viewers who liked two other films. |
| 30 | 9912484 | 1 / 0 / 0 | Ambiguous | Attacks rating bombing and other users; support for the film is indirect. |
| 31 | 5089658 | 1 / 0 / 0 | Ambiguous | “루도를 내비둬” has no clear sentiment without scene context. |
| 32 | 3812271 | 1 / 0 / 0 | Model error | “마초영화의 진수” praises it as an exemplar of the genre. |
| 33 | 7903988 | 1 / 1 / 0 | Ambiguous | Describes a heart-shaped hook detail; appreciation is possible but implicit. |
| 34 | 9573525 | 0 / 1 / 1 | Ambiguous | “표현할수 없는 영화” can be praise or criticism. |
| 35 | 593166 | 0 / 1 / 0 | Model error | Repeated throat clearing throughout the film suggests discomfort or disapproval. |
| 36 | 8775671 | 0 / 1 / 1 | Ambiguous | Discusses ranking and a possible ten-point incentive, not the film. |
| 37 | 8979879 | 1 / 0 / 0 | Ambiguous | “못받으면 아까울듯” lacks the object needed to interpret the sentiment. |
| 38 | 7021061 | 1 / 0 / 1 | Model error | “개재밋다” explicitly says it is very fun despite the slangy first clause. |
| 39 | 2170409 | 0 / 1 / 0 | Ambiguous | Says entertainment was gained at the expense of emotion; mixed evaluation. |
| 40 | 10003779 | 1 / 1 / 0 | Model error | Says eleven points are insufficient and it deserves one hundred. |

Preliminary totals: **26 model errors**, **12 ambiguous reviews**, and **2 possible rating-label mismatches**. These categories describe the 40 selected examples only; the sample was chosen from errors by at least one model on one seed and is not a random sample of all test reviews. Several errors involve sarcasm, colloquial Korean, or a positive turn after criticism. The two mismatch flags are hypotheses, not verified errors in the corpus labels. A human reviewer should confirm or revise each row before these totals are used as paper findings.
