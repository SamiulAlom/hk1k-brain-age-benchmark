# Commit log of the analysis plan, freeze files, notebooks and final outputs

**The hashes below refer to the private working repository, not to this public one.** They cannot be opened or
checked here; the list is given as a record of order and dates. It is the unedited output of `git log` (author date,
full hash, subject), newest first, limited to four paths of this study: `analysis_plan.md`, `design/freeze/`,
`notebooks/` and `outputs/final/`.

- Commits before 2026-12-01 07:39 +0600 belong to an earlier plan on another dataset, which was set aside before this
  study began.
- The full plan was frozen in commit `0129e6ceb` (2026-12-01 17:49 +0600).
- `plan_commit` in `design/freeze/FREEZE_MANIFEST.json` (`846f56636`) is not in this list: it is the commit the working
  repository stood at when the manifest was written, one step before the freeze commit, and it did not change these
  paths.

| Date | Commit | Subject |
|---|---|---|
| 2026-12-12 12:26:41 +0600 | 640f004148bb3e1fd94c1cf6464abc544d6a274f | project-2 p5: manuscript v2 in Word (new introduction, related work, comparison table, ROC and per-group metrics), two authors, classic Figure 1; proofread 106 applied |
| 2026-12-12 11:36:42 +0600 | f8b2aefe1247d61e1e03de8057409c7eb4f1d82b | project-2 p5: D9 ROC, per-group metrics and added explanations registered before computing (Codex 103-105 GO) |
| 2026-12-12 10:57:13 +0600 | 51018e10f2a80d3a726a23012fc6c55ccb879c7e | project-2 p5: paper rewritten after the human's feedback (common metrics, equations, prose, figures, tables); checks 099/100 applied, pack refreshed |
| 2026-12-12 10:15:17 +0600 | c504c93c550a6d34e446c1db5b1e3105b963ba66 | project-2 p5: D8 additional common metrics registered before computing |
| 2026-12-12 08:55:51 +0600 | d5925c44422a4840de4ad486aca2134b692a259d | project-2 p5: proofread round 2 applied, submission pack and code-package builder prepared for checkpoint 5 |
| 2026-12-12 08:33:44 +0600 | f54be91f725d4c07094b5829ef34e22bd3c287cb | project-2 p5: Table S1 states the raised XAI computing limit (D7) and D2-D4 fully; 08d as executed |
| 2026-12-11 17:06:40 +0600 | ff6a1077b57719362383ae48fe1e227fc1bf7e5b | project-2 p5: PMEA pack after Aibro + proofreader; ready for checkpoint 5 |
| 2026-12-11 16:40:03 +0600 | 2a311334b49b7de35e18e93cfc93c7a7770e31aa | project-2 p5: PMEA LaTeX pack (Harvard refs, structured abstract), shortlist v2 |
| 2026-12-09 17:57:44 +0600 | 4a9c09af9545e3553449a6bf95133c7d786eed76 | project-2 p5: Jon's changes - supplement S1-S8, Fig. 6 XAI, AI statement to separate file, text fixes |
| 2026-12-09 17:50:13 +0600 | 7bab5f712aa71fff982fe4f3a4a207d58907047a | project-2 p5: D7 copied into analysis_plan section 10 after 09 ended |
| 2026-12-09 17:38:43 +0600 | 9f5526cb449b71428edbd98f587a3be52959ebb5 | project-2 p5: 09 XAI done (restricted F*+D*), section 4.5, gates no FAIL |
| 2026-12-09 14:24:20 +0600 | e8e44bea7eee1cc92aa6934cc549cfa8c9363b93 | project-2 p5: D7 moved to design/freeze (09 pins the plan hash); plan restored |
| 2026-12-09 14:11:18 +0600 | 0410953e415a27c775688f9bea96ba5cf1798bab | project-2 p5: D7 XAI budget 10 units, one budget constant for both guards (Codex 062/063) |
| 2026-12-08 18:48:52 +0600 | e535650cf1209b55539834a8344ecb19d54995f9 | project-2 p5: notebook 09 XAI, Codex 061 GO |
| 2026-12-08 18:34:28 +0600 | 69ecf14d0b5b7d1272c075a05bc92a516ffc572f | project-2 p5: result tables T1-T3, figures R1-R4; notebook 09 built (review pending) |
| 2026-12-08 18:19:06 +0600 | 2b5c6f7a2ff6d9714da4988e4a1da1dd567752e5 | project-2 p5: 08c/08d outputs (locked-test scored once, audit pass); figure plan 020 |
| 2026-12-08 18:14:17 +0600 | e3cb8b182b22f62c2a0db2768c38591047dc0b7c | project-2 p5: 08d attempt 1 registered |
| 2026-12-08 10:03:00 +0600 | 5c97d0bc665a164c5a55343abb87f8facf44801e | project-2 p5: launcher splits log on newline only (Codex 051 GO) |
| 2026-12-08 10:00:25 +0600 | 8a3600b25a0f1a8db10788958a35346729ed8ce9 | project-2 p5: launcher single log snapshot, case-normalised paths (Codex 050) |
| 2026-12-08 09:56:40 +0600 | c2f7ee871589f93f6d1b8692601ea82fdf0d3cbb | project-2 p5: audit under launcher lock (Codex 049) |
| 2026-12-08 09:51:55 +0600 | 73024b0ed3ed4c8ac0231fc6167789e3e1e55984 | project-2 p5: launcher audit ties scores to publication (Codex 048) |
| 2026-12-08 09:44:44 +0600 | 1640b4d0acee221e6ebc733291d46f7f5531f3f7 | project-2 p5: launcher audit and fixes after Codex 047 |
| 2026-12-08 09:36:44 +0600 | 5965aed76f519a9eda8dd9f1a90b19c092c12e1b | project-2 p5: fix test line |
| 2026-12-08 09:36:27 +0600 | 8305c4dece8f01e2cfe51c3bb86413a58ecc6c04 | project-2 p5: 08c/08d and launcher fixes after Codex 046 |
| 2026-12-08 09:28:44 +0600 | 5344cd0e64d6a7149f27a52afbc1a912537ec715 | project-2 p5: 08c/08d fixes after Codex 045 |
| 2026-12-08 09:18:42 +0600 | 10631af08ad5e9134f635180ac3480737b8b644e | project-2 p5: 08c/08d fixes after Codex 044 |
| 2026-12-08 09:09:45 +0600 | c655f871da0dd33b9867705047036cbdf3a171a7 | project-2 p5: 08c/08d fixes after Codex 043 |
| 2026-12-08 08:57:32 +0600 | 4a0281c037e11b8b4f9fdce412cd1011d55b2c93 | project-2 p5: build 08c (freeze + T predictions) and 08d (scoring); tests |
| 2026-12-07 19:53:29 +0600 | e174beb9c7790d7803cdcfd6b19409a6b5dd2c75 | project-2 p5: 08b final feature fits complete |
| 2026-12-07 14:24:22 +0600 | 0c687afd77fed02b94e3d8925e053e12c6de6471 | project-2 p5: 08a final neural fits complete |
| 2026-12-07 09:34:33 +0600 | 6a7b47882d59568be102f009f47345909de1ee6c | project-2 p5: 08a/08b minor fixes after Codex 039 (GO after fixes) |
| 2026-12-07 09:29:18 +0600 | 38e4380c19bc82ba4a8f87ca6e6d3bd9d7d74c3d | project-2 p5: 08a self-test fix after Codex 038 |
| 2026-12-07 09:21:33 +0600 | cdf8e26273d075e16a6fa28b5a7f8da7269ccc5c | project-2 p5: 08a/08b fixes after Codex 037 |
| 2026-12-07 09:12:13 +0600 | cf98163cccf326509ba687d4cb41c236bcc22a02 | project-2 p5: notebook 08b built (final feature fits) |
| 2026-12-07 00:36:57 +0600 | 5d3b962e1749360956d1e4934d29c15143dc341d | project-2 p5: notebook 08a built (final neural fits) |
| 2026-12-07 00:31:32 +0600 | 90ffa494a66f3437157f86008b72b753c5c05731 | project-2 p5: notebook 08 design |
| 2026-12-07 00:30:14 +0600 | 54cd8a78919de027ca6a98a682cf9a8512dd87d4 | project-2 p5: 07b and 07d complete, D6 in plan, 07c selections |
| 2026-12-04 14:27:18 +0600 | a6161b4dae302408862b5160a82391e99426f321 | project-2 p5: notebook 07d (D6 full-schedule cross-fit) |
| 2026-12-04 14:26:49 +0600 | 49ee618f81bb19956ad03f6149aa6f9ab8f26cc1 | project-2 p5: D6 registered (full-schedule refits), human approved |
| 2026-12-04 10:53:24 +0600 | cad73f0774250506a127708bb665902cd93259b5 | project-2 p5: notebook 07 cross-fit and selections, Codex 033-034 applied; compute re-projection |
| 2026-12-04 10:29:59 +0600 | 1038e263e2ca7b178de26c61ceaa2797303b759d | project-2 p5: recipe search COMPLETE (06a-06f); D5 appended to the plan |
| 2026-12-02 23:35:07 +0600 | 77fc4af3a1b77d115a2bae2abc506f4dde9536b6 | project-2 p5: D5 registered (common-metric figures, XAI secondary) before any XAI run; human orders 2026-12-02 |
| 2026-12-02 22:12:50 +0600 | 6727fececf408876eaa4524c16debdf0c3da9fc3 | project-2 p5: 06 scheduler v17 (shard-wide cost-class history), Codex 032 GO |
| 2026-12-02 10:27:47 +0600 | cfc8fc88b6a9095001dbbde402a1c86d0be8d84a | project-2 p5: 06 scheduler v16 (per-cost-class budget estimate, trial identity unchanged), Codex 031 |
| 2026-12-01 20:01:59 +0600 | 02ad63b34f9ad346c6ae325d1344e6898debb2bb | project-2 p5: notebooks 06a-06f fail-fast runner, Codex GO (029) |
| 2026-12-01 19:28:23 +0600 | 3e9b1861fb07638f7fa6fe32463b5af234b449ea | project-2 p5: notebooks 06a-06f (registered recipe search), Codex reviews 016-024 |
| 2026-12-01 17:49:38 +0600 | 0129e6ceb7c4e049cb01be4d44bc52c82d2dab0a | project-2 p5: step 2 plan approved and frozen |
| 2026-12-01 17:31:04 +0600 | fba0fd0ffd0864df12a2fa264bf8d65bd6ed56fe | project-2 p5: plan section 6 proposed for freeze (Codex 015, council applied) |
| 2026-12-01 16:54:35 +0600 | 1563edfe987659e2e1d861d1e1b1fa531ec74c67 | project-2 p5: step 1 G1 GO (decision 014); resumable notebook 05 |
| 2026-12-01 11:23:15 +0600 | a2ce68a0e25b8e38b480319e6efb4f1150affca2 | project-2 p5: notebook 05 after Codex 011 fixes; Taha GO |
| 2026-12-01 11:12:26 +0600 | 3749778a5554e7bb01a0763a79cae6d90eb38bd1 | project-2 p5: step-1 benchmark notebook 05 |
| 2026-12-01 11:06:14 +0600 | 736525920b9394ef183bec7707d69bd0dec88b22 | project-2 p5: benchmark v3; plan section 5 (step 1, G1 both, budget rule) registered before step 1 |
| 2026-12-01 09:27:19 +0600 | 723c3261eab98e157ce6d567f4cab82c47bb14a3 | project-2 p5: HK1K G0 notebooks after Codex 010 fixes; Taha GO for 03 |
| 2026-12-01 09:23:22 +0600 | a809935cc340ab49c250bf48cad4d009a60f06b5 | project-2 p5: Codex 010 review, deviation D2 |
| 2026-12-01 09:17:22 +0600 | f97e815d7733050db85b383a4ad16ff9190d41e6 | project-2 p5: HK1K G0 notebooks, deviation D1 registered before signals |
| 2026-12-01 09:04:46 +0600 | e724d2d8d61f0bd10867a705177c79b5e1af0cc4 | project-2 p5: plan table separator |
| 2026-12-01 09:04:40 +0600 | 544cc5ba1bc0188afc8618414ae49b1deeb387f8 | project-2 p5: plan table header fix (no content change) |
| 2026-12-01 09:04:34 +0600 | 3f8aa870a6a02bd419074186262090827f60222d | project-2 p5: HK1K analysis plan (split, step Z, G0) registered before signals; HealthRing plan archived |
| 2026-12-01 07:39:18 +0600 | ca2a9747a5f696e152b09b1c9e2e40d979a50e51 | project-2 p5: HK1K picked (decision 008), listing notebook |
| 2026-12-01 00:35:56 +0600 | 0b0ef920bab95bfdfbc96487b20c6d358230c07a | project-2 p5: G0 notebook implements D5 |
| 2026-12-01 00:33:22 +0600 | 3bc6dabbca847fbd3ca8fb00bde2073b42964d58 | project-2 p5: G0 run 2 returned (damaged ring2 member); deviation D5 |
| 2026-12-01 00:20:40 +0600 | 3e1cdbe0d4edb9af9c11cf83f3ccf85e20d8f905 | project-2 p5: G0 notebook 7z CRC-tested extraction (after Codex 008) |
| 2026-11-30 23:59:24 +0600 | 0b1c43ec6d2c2b9acf1e16ce06d27e126b574d39 | project-2 p5: G0 notebook v5 (Codex 007 fix code applied); Taha GO |
| 2026-11-30 23:51:58 +0600 | ddd8d0e5272b2071e638ff7ccd12073b1c298b23 | project-2 p5: G0 notebook v4 |
| 2026-11-30 23:46:43 +0600 | e1e8173b8ee4c789627bc1e9f9cd59c3e9c12dc4 | project-2 p5: Codex 006 re-check, deviation D4 |
| 2026-11-30 23:39:30 +0600 | a29473c131fd79f6a3cba06bed5bb2aa3da5e0cb | project-2 p5: G0 notebook v3 (Codex 005 fixes, D3 fold rule) |
| 2026-11-30 23:35:41 +0600 | 4ab6c47593e5e161f23e4afee8c15ca1d0ab09b0 | project-2 p5: deviation D3 Study-3 fold rule before data |
| 2026-11-30 23:29:35 +0600 | 7f70350866e3c741074464a223433f85475393e9 | project-2 p5: G0 notebook after Codex review 004, deviations D1-D2 registered before data |
| 2026-11-30 23:10:17 +0600 | 70356c1a72c20e53bcb83df9ddbc4571ece04679 | project-2 p5: analysis plan Freeze 0 and G0 gate registered before data |
