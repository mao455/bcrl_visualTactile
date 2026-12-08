"""Deferred one-round dual-method sensor-teacher collection entry."""
import argparse
import json
from visuotactile.dual_dagger_collection import prepare, collect, verify_completion_gate, aggregate_shared, build_completion_gate, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['verify-gate', 'build-gate', 'prepare', 'collect', 'aggregate'])
    parser.add_argument('--gate')
    parser.add_argument('--output')
    parser.add_argument('--data-root')
    parser.add_argument('--stages', help='JSON mapping method -> stage epoch -> config/frontend/backend/evaluation')
    parser.add_argument('--destination')
    parser.add_argument('--families', nargs='+')
    parser.add_argument('--method', choices=__import__('visuotactile.dual_methods',fromlist=['VISUAL_METHODS']).VISUAL_METHODS)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.stage == 'verify-gate':
        if not args.gate: parser.error('--gate required')
        gate, _ = verify_completion_gate(args.gate)
        print(json.dumps(dict(ready=True, methods=list(gate['methods']))))
    elif args.stage == 'build-gate':
        if not args.stages or not args.gate: parser.error('--stages --gate required')
        from visuotactile.dual_data import path
        print(json.dumps(build_completion_gate(args.gate,json.loads(path(args.stages).read_text()))))
    elif args.stage == 'aggregate':
        if not args.output or not args.destination: parser.error('--output --destination required')
        print(json.dumps(dict(manifest=aggregate_shared(args.output,args.destination))))
    elif args.stage == 'prepare':
        if not all((args.gate, args.output, args.data_root, args.families)):
            parser.error('--gate --output --data-root --families required')
        print(json.dumps(prepare(args.gate, args.output, args.data_root, args.families)))
    else:
        if not args.output or not args.method: parser.error('--output --method required')
        raise RuntimeError('All 16 registered opportunities are exhausted; current A1/A2/B contract allows shared historical corrections only, no new collection')


if __name__ == '__main__':
    main()
