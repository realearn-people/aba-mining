#!/bin/bash
# Builds the ICCMA 2025 ABA solvers from the authors' repositories, then times DS-PR on every claim.
B=${SOLVERS:?set SOLVERS to the folder with the four cloned repositories}; W=$(cd "$(dirname "$0")" && pwd); MT=$B/acbar/mu-toksia-multiquery
[ -x $B/venv/bin/aspforaba ] || { python3 -m venv $B/venv && $B/venv/bin/pip -q install $B/aspforaba; }
[ -x $B/100ba/ufs/build/release/bin/aba2sat ] || { (cd $B/100ba/lib/cadical-2.1.3 && ./configure >/dev/null && make -j2 >/dev/null 2>&1); (cd $B/100ba/ufs && make r 2>&1 | tail -5); }
[ -x $MT/mu-toksia ] || (cd $MT && bash ./build.sh 2>&1 | tail -5)
mkdir -p $W/tmp; printf 'MUTOKSIA_PATH=%s\nTEMP_PATH=%s\n' $MT/mu-toksia $W/tmp > $B/acbar/.config
echo "== versions"; $B/venv/bin/pip list 2>/dev/null | grep -i -E 'aspforaba|clingo'
for r in aspforaba 100ba acbar MS-DIS; do echo $r $(git -C $B/$r rev-parse --short HEAD); done
lscpu | grep 'Model name'; python3 --version; ls -la $B/venv/bin/aspforaba $B/100ba/ufs/build/release/bin/aba2sat $MT/mu-toksia
cd $W
cat > config.json <<J
{"linear": {"cmd": ["python3", "$W/linear.py", "{f}", "{q}"], "variant": "set"},
 "aspforaba_set": {"cmd": ["$B/venv/bin/aspforaba", "-f", "{f}", "-p", "DS-PR", "-a", "{q}"], "variant": "set"},
 "aspforaba_single": {"cmd": ["$B/venv/bin/aspforaba", "-f", "{f}", "-p", "DS-PR", "-a", "{q}"], "variant": "single"},
 "100ba_ufs": {"cmd": ["$B/100ba/ufs/build/release/bin/aba2sat", "-p", "DS-PR", "-f", "{f}", "-fo", "i23", "-a", "{q}"], "variant": "single"},
 "acbar": {"cmd": ["python3", "$B/acbar/acbar.py", "-f", "{f}", "-p", "DS-PR", "-a", "{q}"], "variant": "single"}}
J
REP=5 TMO=60 python3 bench.py config.json results_ds_pr.csv
# MS-DIS: credulous acceptance under admissible semantics, on the compiled frameworks, with ASPforABA DC-CO as reference
$B/venv/bin/pip -q install clingraph pillow; export PYTHONPATH=$W/stub
echo "framework,claim,msdis,seconds,aspforaba_dc_co" > results_msdis_dc.csv
python3 -c "
import json
for n,m in json.load(open('aba/meta.json')).items():
    if n.endswith('__gold'):
        for h,q in m['queries'].items(): print(n,q,h)" | while read n q h; do
  python3 to_lp.py aba/$n.single.aba tmp/$n.lp; s=$(date +%s.%N)
  timeout 60 $B/venv/bin/python $B/MS-DIS/msdis.py -f aba -p tmp/$n.lp -b "g(x$q). tt(ta). at(dabf)." > tmp/$n.$h.dispute 2>&1; e=$(date +%s.%N)
  echo "$n,$h,$(tail -n1 tmp/$n.$h.dispute),$(echo "$e-$s"|bc),$($B/venv/bin/aspforaba -f aba/$n.single.aba -p DC-CO -a $q | head -1)" >> results_msdis_dc.csv
done
