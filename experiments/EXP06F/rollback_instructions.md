# EXP-06F Rollback Instructions

If it is ever necessary to revert the production system back to the exact pre-EXP-06F baseline:

## 1. Fast Rollback via Baseline Backups
Run the following commands from the repository root:

```bash
# Restore backend API and OOD metadata
cp experiments/EXP06F/baseline_backup/app.py.bak src/server/app.py
cp experiments/EXP06F/baseline_backup/ood_metadata.json.bak models/ood_metadata.json

# Restore frontend interface
cp experiments/EXP06F/baseline_backup/app.js.bak web/app.js
cp experiments/EXP06F/baseline_backup/index.html.bak web/index.html
cp experiments/EXP06F/baseline_backup/styles.css.bak web/styles.css
```

## 2. Restart Services
```bash
# Terminate running servers if active
kill -9 $(lsof -t -i:8008) 2>/dev/null
kill -9 $(lsof -t -i:5174) 2>/dev/null

# Restart pre-EXP-06F baseline servers
.venv/bin/python src/server/app.py 8008 &
.venv/bin/python src/server/frontend_server.py 5174 &
```

## 3. Git Checkpoint
The commit hash at the time of baseline preservation was:
`867047da72bb112583ead35f60f80ee81450872e`
