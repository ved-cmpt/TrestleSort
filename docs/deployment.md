# Deployment

**Status: not live yet.** A link appears here only after the public site has been checked.

| | |
|---|---|
| Main host | Streamlit Community Cloud, free plan |
| Repository and branch | `ved-cmpt/TrestleSort`, `main` |
| Entry point | `app.py` |
| Python | 3.11 |
| Packages | `requirements.txt` only |
| Secrets, database, paid services | none |

The app reads the finished files in `release/`. It does no training, needs no other server and stores nothing. Reviews live in the memory of one browser session and disappear with it.

## Deploy

1. Sign in at https://share.streamlit.io with GitHub.
2. Choose **Create app**, then deploy from GitHub.
3. Repository `ved-cmpt/TrestleSort`, branch `main`, main file `app.py`.
4. In **Advanced settings** choose Python 3.11. Leave the secrets box empty.
5. Deploy and read the log. It must show Python 3.11 and no error.

The Python version cannot be changed later. To change it, delete the app and create it again with the same address.

## Checks before a release

```
python tasks.py test
python tasks.py verify
python scripts/check_claims.py
python scripts/build_report.py --check
python scripts/clean_install.py
```

`verify` recomputes the scores from the saved predictions with code that is separate from the training code, matches the tagged numbers in the docs with the release, then uses the app in a real browser. `clean_install.py` installs only `requirements.txt` in a new environment and measures start time and memory.

## Checks after a release

Open the site in a private window, once at desktop size and once at phone size.

1. The landing page opens without a sign-in.
2. An example gives the same trade as `python tasks.py serve` gives on your computer.
3. Unknown wording goes to a person.
4. A saved review can be exported and does not appear in a second private window.
5. The Models screen shows the held-out results and the class sizes.
6. The browser console shows no error.

## Redeploy

A push to `main` updates the site. Wait for the green checks and repeat the list above. If the site still shows the old version, choose **Reboot app** in the app menu.

## Go back

Undo the change with a new commit. Never rewrite the history.

```
git revert <commit>
git push origin main
```

`release/` is part of the repository, so code, models and published numbers go back together.

## Sleep

Free apps go to sleep after a time without visitors. The next visitor sees a wake-up button or waits for a cold start. This is normal. Nothing here sends traffic to keep the app awake, and nothing should.

## Backup host

Use Render only if the main host does not work. `Dockerfile` and `render.yaml` are ready for its free plan, which has 512 MB of memory and a small share of one processor.

1. Measure first: run `python scripts/clean_install.py` and look at `peak_mb` in `runs/clean_install.json`.
2. Build and try the container:

   ```
   docker build -t trestlesort .
   docker run --rm -p 7860:7860 -m 512m trestlesort
   ```

3. On Render choose **New**, **Blueprint**, and select this repository. If it asks for payment details, stop.
4. Render sets `PORT`. The container reads it and uses 7860 when it is missing.

| Measurement | Value |
|---|---|
| Peak memory, one visitor | 123 MB |
| Peak memory, three visitors | 124 MB |
| Cold start on this computer | 1.5 s |
| First page after a cold start | 2.4 s, then about 0.4 s |
| Container with a 512 MB limit | Starts, answers and predicts, about 110 MB in use |

If the peak is close to 512 MB, the app does not fit the backup plan.

Automatic deploys are off in `render.yaml`. To redeploy, use **Manual Deploy**. To go back, pick an earlier deploy and choose **Rollback**. The free plan also sleeps without visitors.

## Known limits

- One small server handles all visitors. Many at the same time will slow it down.
- A restart, a new deploy or a long pause ends every session and removes unsaved reviews. Export them first.
- The site is public. Visitors should use made-up text only.
