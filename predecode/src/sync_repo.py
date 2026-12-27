"""Copy only explicit research artifacts into the existing separate repository branch."""
import subprocess,shutil,re,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]
repo=src.parent/'research-repo'
branch=subprocess.check_output(['git','branch','--show-current'],cwd=repo,text=True).strip()
assert branch=='research/predecode-reading'
dst=repo/'predecode'
# Both paths must match our own previous complete, scanned copy.
ledger=src/'cache/.published-files.json'
ledger.parent.mkdir(exist_ok=True,parents=True)
seen=json.loads(ledger.read_text()) if ledger.exists() else {}
def stamp(p):
    t=p.stat()
    return [t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns]
from public_manifests import release_files
for pat in [
'logs/do-arc',
'data/dolocal/do-*.json.gz','logs/do69','logs/do73','logs/do77','logs/do81','logs/do-check','logs/release-verify',
'report/Apache-2.0.txt','logs/patch-check','logs/patch-build','logs/patch-public','logs/kit-check',
'data/dnlocal/dn-smol.json.gz','logs/dn-live','logs/dn-check','logs/peers-fast',
'data/dmlocal/dm-smol.json.gz','logs/dm-live','logs/dm-check',
'logs/peers-live','logs/peers-qwen',
'data/dllocal/dl-smol.json.gz','data/dllocal/dl-qwen.json.gz','logs/dl-check','logs/dl-live','logs/dl-qwen','logs/peers-build','report/peers.json',
*release_files(src),
'data/dklocal/dk-smol.json.gz','logs/dk-live','logs/dk-check','logs/dl-dev','data/dllocal/dl-dev.json.gz',
'data/dbverify/db-*.json.gz','data/dbverify/dc-*.json.gz','data/dbverify/cz-*.json.gz','report/branches.json','logs/cards-build','report/research.pdf','logs/paper-build','results/di-certified.json','data/dilocal/di-*.json.gz','data/dilocal/di-evidence-full.npz','data/djlocal/dj-*.json.gz','logs/dj-24','logs/dj-36','logs/dj-check','logs/di-live','logs/di-full','logs/di-check',
'data/czlocal/cz-qwen.json.gz','data/dhlocal/dh-*.json.gz','data/dflocal/df-*.json.gz','data/dglocal/dg-qwen.json.gz','logs/cz-amd-qwen-*','logs/df-amd','logs/dg-qwen-final','logs/dg-refs-qwen','logs/dg-refs','logs/dg-both','logs/df-check','logs/dh-live','logs/dh-check','logs/dh-lp','logs/di-three','data/dilocal/di-evidence-three.npz','report/reference-qwen.json',
'logs/dh-tests','logs/ghost-mass','data/delocal/de-*.json.gz','logs/de-amd','report/reference-smol.json',
'data/ctlocal/ct-*.json.gz','logs/ct-ms-run','logs/ct-ms','logs/cl-ms','logs/dg-identity','logs/dg-check','data/dglocal/dg-smol.json.gz','logs/dg-smol-final','data/ddlocal/dd-*.json.gz','logs/dd-amd','indexbridge/review_dependency.json','indexbridge/review_mass.json','indexbridge/review_dc.json','indexbridge/review_vocab_smol.json','indexbridge/review_vocab_qwen.json',
'logs/cw-xeon','data/czmain/cv-*.json.gz',
'data/czmain/cz-*.json.gz','data/czmain/cw-*.json.gz','indexbridge/review_ghost.json','indexbridge/block_gap*.json','indexbridge/block_gap.html','indexbridge/block_gap_check.js',
'data/dc*/dc-*.json.gz','logs/dc-audit','logs/dc-amd','logs/ghost-live',
'data/dalocal/da-*.json.gz','logs/da-amd',
'logs/dc-debug',
'report/*.template','report/*.css','report/*.js','report/decoder_words.json','logs/lab-build','logs/lab-test','data/ctqwen/ct-*.json.gz','logs/ct-uq','logs/cz-pilot','logs/cz-fast','logs/cz-graph','data/czlocal/cz-smol-pilot.json.gz','data/czlocal/cz-smol.json.gz','data/dblocal/db-smol.json.gz','logs/cz-amd-smol','logs/db-amd','logs/cz-analysis','logs/da-debug','logs/da-ops',
'intsafe/decoder_files.json',
'logs/cy-sim','logs/cy-amd','logs/cy-result','data/cypairs/cy-*.json.gz','data/cylocal/cy-*.json.gz',
'logs/cm-cpu','logs/cm-gpu','logs/cq-cpu','logs/cq-gpu','logs/cu-xeon-audit','logs/cv-smoke','logs/cv-detail','logs/cv-host','logs/cw-smoke','logs/cw-detail','data/cv*/cv-*.json.gz','data/cv*/cv-probe.json','data/cw*/cw-*.json.gz',
'results/doctor-*.json','logs/doctor-test','logs/cu-smoke','logs/cu-amd','logs/cu-amd-audit','data/cu*/cu-*.json.gz',
'data/cklocal/ck-*.json.gz','logs/ct-codec','logs/cs-detail','logs/cs-smoke','data/csisolate/cs-*.json.gz',
'logs/cc-gpu','logs/cp-causal','logs/cr-groups','logs/cr-cie-final','logs/cr-hef-final','logs/cq-cie-final','logs/cq-hef-final',
'data/cq*/cq-hardware-*.json','logs/cq-browser','logs/cq-smoke','logs/cq-replay','logs/ck-ms-analysis',
'logs/cr-check','logs/cr-demo','logs/cq-first','logs/cq-second','logs/cq-pack','logs/cr-hef-dev','logs/cr-cie-dev','logs/cc-cpu','logs/ck-uq','logs/cl-uq','indexbridge/critical_check.json','logs/cp-smoke',
'logs/ca-pairs','logs/ca-test','logs/cb-analysis','logs/cm-final','indexbridge/finite_check.json','factcheck/rte_agreement.csv','data/cpstate/cp-*.json.gz','logs/co-summary',
'logs/ck-proof','logs/ck-smoke','logs/cl-smoke','logs/cm-tests','logs/cm-bank','logs/cm-smoke','logs/cf-summary','logs/ck-ms','indexbridge/review_*.json',
'data/clqwen/ck-*.json.gz','data/cm*/cm-hardware*.json','data/cbgpu/ca-*.csv','data/cbgpu/ca-*.json',
'logs/ca-finaldev','logs/by-confirm','logs/cg-tests','logs/cg-net','logs/cg-fused','logs/cg-amd','data/cg*/*.json.gz','logs/ci-tests','logs/ci-cpp','logs/ci-prof','logs/ci-fused','logs/cj-smoke','logs/cj-micro-amd','data/cfkernel/cj*.json.gz',
'factcheck/multi_files.json','results/ca*.json','guard/*.txt',
'logs/ce-audit','logs/ce-input','logs/ce-run','logs/bw-score','logs/by-held-fetch','logs/by-held-pack','logs/by-coder',
'logs/cf-check','logs/cf-audit-small','logs/cf-smoke','logs/cf-fit','intsafe/*.py','intsafe/*.cpp','intsafe/*.md','intsafe/*.html','intsafe/*.js','intsafe/*.txt','data/cf*/cf*.json.gz',
'factcheck/portability/*.csv','factcheck/portability/*.json','factcheck/portability/*.json.gz','factcheck/portability_view.html','factcheck/*.sha256','factcheck/model_exports.json',
'logs/cc-engine','logs/cc-policy','logs/cc-smoke','data/cc*/cd-hardware-*.json','logs/cc-vis','logs/cc-checked','logs/cc-dev4','logs/cc-out','logs/cb-caps','logs/ca-assets',
'logs/bt-pilot.score','logs/bt-pilot.diag','logs/bt-pilot.ceil','logs/bt-pilot.cheap',
'data/bylive/by-hardware-*.json','data/bycode/by-hardware-*.json','data/cb*/cb-*.csv','data/cb*/cb-*.json','results/*.csv.gz','guard/*.html','guard/*.js',

'logs/cb-first','logs/cb-counter','logs/ca-expansion','logs/ca-growth-dev','logs/bz-envelope','logs/bz-examples','logs/bz-ledger4','logs/bz-reset4','logs/by-dev8','guard/*.py','guard/*.hpp','guard/*.cpp','guard/*.md','guard/*.json','logs/by-test','logs/by-engine','logs/by-cross','logs/by-bundle','logs/by-pack','logs/by-dev4','logs/bw-grid','logs/bt-replay','pageread/*.py','logs/bx-input','logs/page-meta','logs/final-axis*','learnsource/confirmation/*.csv','learnsource/reserve/*.csv','indexbridge/results/n64/*.csv','indexbridge/results/n64/*_audit.json','indexbridge/results/n64/overview.svg',
'logs/bu-input','logs/bu-tests','logs/bu-dev','logs/bv-quart','logs/bv-dev','caucus/*.md',
'logs/bt-smoke-arc.json','logs/cx-factor','logs/cx-structure','logs/dual-groups','logs/fold-resume','indexbridge/*.py','indexbridge/*.md','indexbridge/*.sha256','caucus/*.py','caucus/receipts.json',
'thought_review/*.log','thought_review/source.sha256','logs/bt-diag','logs/cx-report','logs/messages-audit',
'logs/final-bc_audit','logs/final-bc_long','logs/final-distant_audit','logs/aelmfp-unpack',
'learnsource/development/*.npz','learnsource/development/*.json','learnsource/development/*.md','learnsource/dict-dev/*.md',
'thought_review/*.py','thought_review/*.md','logs/bt-test-score','logs/bt-branch','logs/bt-numbers','logs/bt-smoke-v2',
'visiongrid/*.py','visiongrid/*.csv','visiongrid/*_result.json','visiongrid/summary.md','data/visiongrid/grid_result.json','data/visiongrid/grid_audit.csv',
'learnsource/*.py','learnsource/*.md','learnsource/pilot/*.json','learnsource/pilot/*.npz','learnsource/pilot/decision.md',
'factcheck/*.md','factcheck/*.py','factcheck/requirements.txt','factcheck/NOTICE.txt',
'thought/*.py','thought/*.md','logs/bt-test','logs/bt-test-real','logs/bt-assembly','logs/bg-full',
'visiongrid/visiongrid.py','visiongrid/preregistration.md','visiongrid/sources.md',
'learnsource/prereg.md','factcheck/preregistration.md','factcheck/fixtures.json','factcheck/pilot.md',
'data/bt*/*.json.gz',
'report/*.csv','report/*.py','native/*.bf16','logs/bq-test','logs/br-audit','logs/br-cli-test','logs/br-run','logs/bd2-audit','logs/bg-9audit','logs/bg-audit-prime','literature/bp-*.txt',
'logs/bo-muon','logs/bo-ouro','logs/bo-muon-val','logs/bo-ouro-val','logs/bo-input','logs/bm-full-check','logs/bc-long-test','logs/bj-audit-test','logs/bj-audit','logs/bc-long','logs/bc-tasks','logs/aq-audit','reports/native/axis/*.json','literature/bo*.txt',
'logs/bp-*','logs/bo-audit','data/axism/*.npz','data/axism/*.csv','data/axism/*.json','data/axiso/*.npz','data/axiso/*.csv','data/axiso/*.json',
'ifmtest/confirm-*.txt',
'demo/names/*.src','demo/names/*.js','demo/names/*.css','demo/names/*.py','demo/names/*.csv',
'logs/bk-data','logs/bk-build','logs/bk-browser','logs/bn-*','logs/bm-repack','logs/ifm3-reversal','logs/bj-dual','logs/bj-repack','logs/bl-audit','logs/bl-pack','logs/bj-unit',
'reports/native/ourdata/*.json','reports/native/choice/*.json','data/factorfull/*.json','data/factorfull/*.npz',
'data/ourobench/*.npz','data/ourobench/*.json','data/ourobench/*.csv',
'data/langpairs/words/*.npz','data/langpairs/cbt/*.npz','data/langpairs/*/*.json',
'data/aelmfp/**/*.npz','data/aelmfp/**/*.csv','data/aelmfp/**/*.json',
'transfer/results/ring/impulse/**/*.pdf','literature/bm*.txt','literature/bn*.txt','literature/bk*.txt',
'data/primem/*/*.csv','data/primem/*/*.npz','data/primem/*/*.json','data/primem/unfinished.json',
'data/latem/*/*.csv','data/latem/*/*.npz','data/latem/*/*.json','data/latem/unfinished.json',
'data/extram/*/*.csv','data/extram/*/*.npz','data/extram/*/*.json','data/extram/unfinished.json',
'logs/bg-repaired','logs/bg-retained','logs/bl-inventory','logs/bl-unit','logs/bl-real','logs/bl-contract','logs/bl-smoke',
'logs/bm-unit','logs/bm-pack','logs/bm-smoke','logs/bm-audit','data/factors/*.npz','data/cbt/*.npz',
'literature/bk-*.txt','literature/au-*.npz','literature/bf-*.txt',
'logs/recheck-*','logs/bk-gap','native/preset.json','logs/nforge-grid','logs/cli-archive',
'logs/bj-inputs','logs/bj-split-verified','logs/bj-pilot-start','logs/bj-local','logs/bj-contract','logs/bj-package','logs/bj-stress-smoke','logs/bj-pilot-final','logs/bj-features',
'reports/native/wordpath/*.json','data/words/*.npz','data/words/*.json',
'literature/aq-*.txt','literature/aq-*.npz','literature/bf-*.npz','literature/be-*.txt','literature/bj-*.txt',
'transfer/results/ring/impulse/**/*.png','transfer/results/ring/impulse/**/*.log',
'dissent/results/channel_flores_packets/*.npz','dissent/results/channel_flores_packets/*.md',
'budget/*.md','reports/budget/elastic/*.json','reports/budget/elastic/*/*.npz','logs/bi-*','logs/cli-test','logs/cli-check',
'logs/nforge-check','logs/nforge-unbundle','data/nforge/bundles.json','data/nforge/**/*.npz','data/nforge/**/*.csv',
'literature/ba-transfer-inputs.json','literature/bi*.txt','literature/ba-*.txt',
'logs/ad-*','data/learnloop/*.json','data/learnloop/*.npz','data/learnloop/*.csv','logs/bh-*','logs/bg-test','logs/bg-lee','logs/bg-repack',
'data/telling/*.npz','data/telling/*.json','data/telling/*.csv','reports/native/generate/*.json','reports/native/bg-quick/lee/*.*',
'literature/bh-opt.txt','literature/bh-random-offline.txt','logs/bg-audit*','data/multi?/*unfinished.json',
'logs/lab-new','logs/bf-input','logs/bf-audit-smoke','logs/bf-pack','logs/bf-smoke','logs/at-dev-check',
'logs/bg-pack','logs/multidial-pilot','data/border/*.json','data/border/*.npz',
'data/multia/*/*.csv','data/multia/*/*.json','data/multia/*/*.npz','data/multib/*/*.csv','data/multib/*/*.json','data/multib/*/*.npz',
'data/multic/*/*.csv','data/multic/*/*.json','data/multic/*/*.npz','reports/native/group-*/*.json',

'logs/browser-light','logs/browser-packed','logs/weight-zip','dissent/results/channel*.svg','dissent/data/flores_kaggle.py',
'logs/an-audit','logs/au-audit','logs/trace-audit','logs/weight-numeric','logs/weight-record','logs/weight-pack','logs/be-check','data/binding/*.json','data/binding/*.npz','logs/knob-curve','literature/bd-*.txt','literature/ba-*.txt','literature/au-*.txt',
'data/onecurve/*.json','data/onecurve/*.csv','data/onecurve/*.npz','data/fired/*.npz','data/fired/*.csv','data/fired/*.json','data/fired/*/*.npz',
'reports/native/contrast/*.json','reports/native/edit/*.json','reports/native/knob-depth/*.json','ifmtest/confirm-offline.txt',
'logs/knob-docs','logs/knob-docs-inventory','logs/compile','logs/contrast','logs/depth-smoke','logs/bc-audit-test','logs/fired-smoke','logs/bc-disk',
'demo/weight/*.py','demo/weight/*.js','demo/weight/*.css','demo/weight/*.src','demo/weight/*.json','demo/weight/*.md','demo/weight/*.csv','demo/weight/*.txt',
'transfer/results/ring/impulse/**/*.csv','transfer/results/ring/impulse/**/*.json','transfer/results/ring/impulse/**/*.npz',
'reports/native/marker/*.json','logs/marker','logs/al-control','ifmtest/confirm-input-check.txt','data/ifmthree/ifm3_results/*.json','data/ifmthree/ifm3_results/*.npz','data/ifmthree/ifm3_results/*.csv',
'data/ifmtwo/ifm_results/**/*.csv','data/ifmtwo/ifm_results/**/*.json','data/ifmtwo/ifm_results/**/*.npz',
'transfer/results/ring/swifold/*.csv','transfer/results/ring/swifold/swifold.png','transfer/results/ring/swifold/swifold.pdf','transfer/results/ring/swifold/*.log',
'data/knobtwo/*.npz','data/knobtwo/*.json','logs/knobtwo-assembly','logs/knob-extra','logs/al-audit','logs/slots-audit','reports/native/knob-extra/plan.json',
'data/knobone/*.npz','data/knobone/*.json','logs/knob-choice','logs/knob-disk','logs/knob-distill','logs/knob-msg','logs/knob-noise-grad',
'logs/knob-pilot','logs/knob-real','logs/knob-unit','logs/knob-assembly','logs/knob-screen','logs/knob-pack',
'transfer/results/ring/prefix/*.csv','transfer/results/ring/prefix/*.png','transfer/results/ring/prefix/*.pdf','transfer/results/ring/prefix/*.log',
'data/lockone/*.npz','data/lockone/*.json','reports/native/lock/*.json','logs/lockstep-unit','logs/lockstep-real','logs/lock-pack','logs/lock-smoke',
'logs/knob-rank','reports/native/knob/*.json',
'demo/original/*.css','dissent/sentence_demo/*.md','dissent/sentence_demo/*.npz','dissent/sentence_demo/*.json','dissent/sentence_demo/*.py',
'logs/browser-model-node','logs/browser-model-check','logs/lab-browser','logs/lab-ui','transfer/results/classify/*.png',
'logs/packet-check','logs/long-audit-smoke','logs/noise24-check','logs/distant-assembly','logs/single-delta','logs/freeze','logs/pulse-pack','logs/pulse-smoke',
'logs/compare-budget-smoke2','logs/codec-verify','logs/original-spec','logs/qa-smol','reports/native/dose/*.f32','reports/native/dose/*.json',
'data/pulse/*.npz','data/pulse/*.csv','data/pulse/*.json','transfer/results/classify/axis_demo.zip','transfer/results/classify/axis_demo*.log',
'demo/original/*.py','demo/original/*.js','demo/original/*.json','demo/original/*.md','demo/original/*.src',
'logs/tempo','logs/tempo-real','logs/long-data','logs/slot-assembly2','logs/contract-assembly2','logs/skipfirst','logs/multistep','logs/qa-new-multi',
'reports/first-skip/*.csv','reports/first-skip/*.npz','reports/native/long-data/*.json','literature/*.csv','literature/*-check.txt',
'data/slotsb/*.csv','data/slotsb/*.json','data/slotsb/*.npz','data/shiftb/*.csv','data/shiftb/*.json','data/shiftb/*.npz',
'data/distant/*.csv','data/distant/*.npz','data/distant/*.json',
'data/ifmtwo/*.json','data/ifmtwo/*.csv','data/ifmtwo/*.npz',
'logs/aa-independent','logs/variable-test','logs/hybrid','logs/common','logs/switch','logs/transmit',
'logs/slot-assembly','logs/contract-assembly','logs/recover-assembly','logs/live-smoke','logs/test-live-smoke',
'demo/live/*.py','demo/live/*.md','demo/live/*.src','demo/live/*.js',
'literature/aj-interval.txt','literature/am-length.txt','literature/an-rank.txt',
'transfer/results/ring/hstart/*.csv','transfer/results/ring/hstart/hstart.png','transfer/results/ring/hstart/hstart.pdf',
'data/slots/*.csv','data/slots/*.json','data/slots/*.npz','data/shifted/*.csv','data/shifted/*.npz','data/shifted/*.json',
'transfer/results/classify/noise_blind_summary.log','dissent/results/channel_packets/*.npz',
'literature/*-check.txt','data/classify/tree-*.pt','data/classify/tree-*.json',
'logs/lmscheck','logs/anchor-report','logs/flow-full','logs/codebook','logs/qamulti',
'data/nforge/fixed/*.npz','data/nforge/fixed/*.json','data/nforge/fixed/*.csv',
'reports/native/switch/*/*.csv','reports/native/switch/*/*.npz','literature/ae-check.txt','literature/af-check.txt','reports/native/distill-smoke/*/*.csv','reports/native/distill-smoke/*/*.npz',
'logs/test-cache','logs/test-primary2','logs/forge-smoke-final','logs/distill-smoke','logs/schedulepilot','logs/recover-sm-final',
'ifmtest/*.py','ifmtest/*.md','ifmtest/*.csv','ifmtest/*.json',
'logs/bends','logs/compare-test','logs/field-invariant-check','logs/budget-check-amp','logs/budget-eval',
'data/swifold/*.csv','data/swifold/*.npz','data/swifold/*.json','data/classify/*.csv','data/classify/*.npz',
'transfer/results/classify/*.csv','transfer/results/classify/*.svg','transfer/results/classify/*.json',
'dissent/results/*.json','dissent/results/*.sha256','budget/*.py','budget/*.json','demo/*.src','reports/budget/smoke/*.csv','reports/budget/smoke/*.npz',
'logs/abcpu','logs/blind','logs/leegrid','logs/zcpu','logs/assess-smoke','logs/clock-ui','logs/driver-smoke','logs/budget-check',
'logs/items','logs/topcells','logs/test-grid','logs/budget-lex','logs/budget-data',
'data/prefix/*.csv','data/prefix/*.npz','data/prefix/*.json','transfer/results/ring/*.sha256',
'data/phase/phase-*.json','data/phase/phase-*.pt','data/phase/phase-*.npz',
'data/yfirst/*.csv','data/yfirst/*.npz','data/ytext/*.csv','data/ytext/*/*.csv','data/ytext/*/*.npz',
'data/nclock/*/*.csv','data/nclock/*/*.npz','data/lms/*.csv','data/lms/*.npz',
'data/hstart/*.npz','data/hstart/*.csv','data/hstart/*.json',
'reports/native/reduced/*.json','reports/native/leegrid/*/*.csv','reports/native/leegrid/*/*.npz',
'logs/qa-english','logs/ydev','logs/ylee','logs/xcpu','logs/single','logs/wiring','logs/sparse',
'dissent/results/*.svg','dissent/examples/*.npz',
'data/lmb/*.csv','data/lmb/*.npz','data/lmcompare/*/*.csv','data/lmcompare/*/*.npz',
'transfer/results/ring/fold/*.csv','transfer/results/ring/offset/*.csv','transfer/results/ring/fold/*.svg','transfer/results/ring/offset/*.svg',
'logs/lmbcheck','logs/field-data','logs/verified_streams','logs/fieldreport','logs/anatomy-final',
'folding/*.py','folding/*.md','native/*.py','native/*.md','results/*.npz',
'logs/regress','logs/dualcheck','logs/jreadcheck','logs/field-check','logs/pilotbase',
'reports/fold/*/*.csv','reports/fold/*/*.npz','reports/native/*/*.csv','reports/native/*/*.npz',
'dissent/Jdemo/*.md','dissent/Jdemo/*.html','dissent/Jdemo/*.c','dissent/Jdemo/*.sh','dissent/Jdemo/*.js','dissent/Jdemo/*.json','dissent/Jdemo/*.wasm','dissent/demo/*.html',
'field/*.cpp','logs/certify','reports/field/*.npz','reports/field/*.pt','results/native-*.npz','literature/*.py','transfer/classify/*.py','transfer/classify/*.md','geometry/*.py','geometry/*.md','field/*.py','field/*.md','cortex/*.py','cortex/*.md',
'logs/quadratic.txt','logs/ucheck','reports/har/*.npz','reports/links/*.csv','reports/links/*.npz','reports/cortex/*.npz',
'transfer/ring/*.py','transfer/ring/*.md','transfer/ring/*.cpp','transfer/ring/*.sh','transfer/results/ring/*.csv','transfer/results/ring/*.svg','transfer/results/ring/cross/*.csv','transfer/results/ring/matched/*.csv','data/random/317/1800.npz','data/random/317/1800.pt','domains/*.py','domains/*.md','domains/*.sha256','domains/*.csv','domains/sources.json','dissent/*.md','universal/*.py','spell/*.py','spell/*.md','transfer/ppm27*.py','transfer/ppm27.cpp','logs/spell-theory.txt','ring/*.md','anchors/*.py','ring/*.py','logs/ringcheck','dissent/*.py','dissent/frozen.md','dissent/locked.sha256','dissent/results/*.csv','README.md','research-log.md','research-state.yaml','requirements.txt','records/links.md','records/results.md','experiments/*.md','src/*.py','literature/*.md','runs/*.py','results/*.csv','results/*.json','results/*.pt','report/*.md','report/*.html','report/*.pdf','report/*.svg','tests/*.py','demo/*.py','demo/*.html','reports/*.gz','LICENSE*','logs/runs.csv','logs/validate.txt','data/manifest.json']:
    for f in src.glob(pat):
        if f.parent==src/'data/lms' and f.name.startswith('measured-sm-x-ru'):
            if ',5904,' not in f.with_suffix('.csv').read_text():continue
        if f.name=='native-ae-sm-test.csv' or f.name=='native-ae-sm-test.npz' or f.name.startswith('native-ae-sm-x-ru'):
            if ',5904,' not in f.with_suffix('.csv').read_text():continue
        assert not f.is_symlink() and f.stat().st_size<(25e6 if f.name=='hella-0.npz' else 20e6)
        key=str(f.relative_to(src))
        target=dst/key
        assert not target.is_symlink() and dst in target.resolve().parents
        before=stamp(f)
        if target.is_file() and seen.get(key)==[before,stamp(target)]:continue
        payload=f.read_bytes()
        if len(payload)!=before[2] or before!=stamp(f):continue
        if re.search(rb'KGAT_[a-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{12,}|hf_[A-Za-z0-9]{16,}',payload):
            raise ValueError(f)
        target.parent.mkdir(exist_ok=True,parents=True)
        if not (target.is_file() and payload==target.read_bytes()):target.write_bytes(payload)
        seen[key]=[before,stamp(target)]
ledger.with_suffix('.tmp').write_text(json.dumps(seen))
ledger.with_suffix('.tmp').replace(ledger)
