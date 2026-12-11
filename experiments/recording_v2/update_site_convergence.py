"""Only local HTML is edited; archive previous scores and disclose stop reasons."""
import json,re,html
from train_convergence import ROOT,OUT,REGISTRY,atomic_json
RESULT=ROOT/'data/convergence_test_20261210'

def main():
    page=ROOT/'submission/Team_박준형_202020733.html';text=page.read_text('utf-8')
    backup=ROOT/'scripts/reporting/site_before_convergence_20261210.html'
    if not backup.exists():backup.write_text(text,encoding='utf-8')
    statuses=[];results={}
    for key in REGISTRY:
        folder=OUT/key
        status=json.loads((folder/'complete.json').read_text('utf-8')) if (folder/'complete.json').exists() else None
        evaluated=RESULT/key/'results.json'
        if evaluated.exists():results[key]=json.loads(evaluated.read_text('utf-8'))
        statuses.append((key,status))
    m=re.search(r'const testTranslationScores=(.*?);\n',text);scores=json.loads(m.group(1))
    for key,result in results.items():
        if key!='classification':
            for split in ('public','hidden'):scores[split][key]=result['splits'][split]
    text=text[:m.start(1)]+json.dumps(scores,ensure_ascii=False)+text[m.end(1):]
    if 'classification' in results:
        # Replace only classification fields, preserving unrelated legacy fields.
        m=re.search(r'const scores=(.*?);\n',text);js=m.group(1)
        region_names={'gyeongsang':'경상도','jeolla':'전라도','chungcheong':'충청도','gangwon':'강원도','jeju':'제주도'}
        for split,metric in results['classification']['splits'].items():
            prefix=split+r":\{n:(\d+),f1:'[^']+',acc:'[^']+'"
            js=re.sub(prefix,lambda x:split+":{n:"+x.group(1)+",f1:'"+f"{metric['macro_f1']*100:.2f}"+"',acc:'"+f"{metric['accuracy']*100:.2f}"+"'",js,count=1)
            start=js.index(split+':{');end=js.index(']]',start)+2;part=js[start:end]
            for region,name in region_names.items():
                part=re.sub(r"\['"+name+r"','[^']+'", "['"+name+"','"+f"{metric['per_class_f1'][region]*100:.2f}"+"'",part)
            js=js[:start]+part+js[end:]
        text=text[:m.start(1)]+js+text[m.end(1):]
    # Training termination details remain in local experiment receipts, not the website.
    text=re.sub(r'<div class="panel" id="convergence-status">.*?</details></div>', '', text, flags=re.S)
    page.write_text(text,encoding='utf-8');(ROOT/'site/dist/index.html').write_text(text,encoding='utf-8')
    RESULT.mkdir(exist_ok=True);atomic_json(RESULT/'combined_leaderboard.json',{'splits':scores})

if __name__=='__main__':main()
