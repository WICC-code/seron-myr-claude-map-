"""Bundle three.js and OrbitControls into out/three_inline.js so the page needs no CDN
(ad blockers block cdn.jsdelivr.net). Requires: npm install three@0.170.0 (in ./node)."""
import sys
base = sys.argv[1] if len(sys.argv) > 1 else 'node/node_modules/three'
T = open(f'{base}/build/three.module.min.js').read()
i = T.rindex('export{'); j = T.index('}', i)
pairs = []
for item in T[i + 7:j].split(','):
    item = item.strip()
    a, b = item.split(' as ') if ' as ' in item else (item, item)
    pairs.append(f'{b.strip()}:{a.strip()}')
three_js = 'const THREE=(()=>{' + T[:i] + ';return{' + ','.join(pairs) + '};})();\n'
O = open(f'{base}/examples/jsm/controls/OrbitControls.js').read()
k = O.index("} from 'three';")
O = 'const {' + O[O.index('{') + 1:k] + '} = THREE;\n' + O[k + len("} from 'three';"):]
O = O.replace('export { OrbitControls };', '')
open('out/three_inline.js', 'w').write(three_js + 'const OrbitControls=(()=>{' + O + ';return OrbitControls;})();\n')
print('wrote out/three_inline.js')
