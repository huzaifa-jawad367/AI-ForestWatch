"""One-time minimal compatibility edit for active report-reader modules."""
import ast
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXCLUDED={'source_snapshot','source_code_snapshot','normalization_snapshots'}
KEEP={
 'Ablations/Sampling-Strategy/evaluate_datamap.py',
 'Ablations/Sampling-Strategy/evaluate_historical.py',
 'Ablations/Sampling-Strategy/evaluate_nonoverlap.py',
 'Ablations/Sampling-Strategy/experiment-B-larger-dataset/build_experiment_B_report.py',
 'Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/build_experiment_B_report.py',
 'Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/common.py',
 'Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/refine_provenance.py',
 'Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/suite.py',
 'Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/run_diagnostics.py',
 'analysis/unified_failure_audit/curation.py',
 'analysis/unified_failure_audit/final_checks.py',
 'analysis/unified_failure_audit/pipeline_audit_report.py',
 'analysis/unified_failure_audit/report.py',
}

def undo(path,text):
    encoded=text.encode('utf-8');starts=[0]
    for line in text.splitlines(keepends=True):starts.append(starts[-1]+len(line.encode('utf-8')))
    edits=[]
    for n in ast.walk(ast.parse(text)):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='source_path':
            arg=n.args[0];a=starts[n.lineno-1]+n.col_offset;b=starts[n.end_lineno-1]+n.end_col_offset
            c=starts[arg.lineno-1]+arg.col_offset;d=starts[arg.end_lineno-1]+arg.end_col_offset
            edits.append((a,b,encoded[c:d]))
    for a,b,v in sorted(edits,reverse=True):encoded=encoded[:a]+v+encoded[b:]
    result=encoded.decode('utf-8').replace('from Docs.document_paths import source_path\n\n','')
    ast.parse(result);path.write_text(result,encoding='utf-8')

def main():
    changed=[]
    for root in [ROOT/'Ablations/Sampling-Strategy',ROOT/'analysis/unified_failure_audit']:
        for path in root.rglob('*.py'):
            if EXCLUDED.intersection(path.parts) or path.name=='paired_runtime.py':continue
            text=path.read_text(encoding='utf-8-sig')
            if path.relative_to(ROOT).as_posix() not in KEEP:
                if 'from Docs.document_paths import source_path' in text:undo(path,text)
                continue
            if '.md' not in text or 'from Docs.document_paths import source_path' in text:continue
            tree=ast.parse(text);lines=text.splitlines(keepends=True)
            # AST columns are UTF-8 byte offsets, even in a Unicode source file.
            starts=[0]
            encoded=text.encode('utf-8')
            for line in lines:starts.append(starts[-1]+len(line.encode('utf-8')))
            edits=[]
            for node in ast.walk(tree):
                if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):continue
                if node.func.attr not in {'read_text','exists','stat'}:continue
                receiver=node.func.value
                a=starts[receiver.lineno-1]+receiver.col_offset
                b=starts[receiver.end_lineno-1]+receiver.end_col_offset
                # Nested path operations have no such calls in these expressions.
                edits.append((a,b,b'source_path('+encoded[a:b]+b')'))
            if not edits:continue
            for a,b,replacement in sorted(edits,reverse=True):encoded=encoded[:a]+replacement+encoded[b:]
            updated=encoded.decode('utf-8')
            tree=ast.parse(updated)
            first=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)))
            updated_lines=updated.splitlines(keepends=True)
            updated_lines.insert(first.lineno-1,'from Docs.document_paths import source_path\n\n')
            result=''.join(updated_lines);ast.parse(result)
            path.write_text(result,encoding='utf-8')
            changed.append(path.relative_to(ROOT).as_posix())
    print('Preserved report-reader compatibility in',len(changed),'modules:')
    print('\n'.join(changed))

if __name__=='__main__':main()
