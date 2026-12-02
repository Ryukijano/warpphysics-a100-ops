import json, os, subprocess, time, datetime as dt
Q = json.load(open('warp_ops/experiment_queue.yaml'))
DL = dt.datetime.fromisoformat(Q['deadline_utc'].replace('Z', '+00:00')).timestamp() - 60 * Q.get('safety_margin_min', 30)
state = []
def write_state():
    L = ['# RESEARCH_STATE', 'updated_utc: ' + dt.datetime.utcnow().isoformat(), '']
    L += ['- ' + s for s in state]
    open('warp_ops/RESEARCH_STATE.md', 'w').write('\n'.join(L) + '\n')
for j in Q['jobs']:
    done = f"warp_ops/results/{j['id']}.done"
    if os.path.exists(done):
        state.append(j['id'] + ': already done, skipped'); continue
    if time.time() + 3600 * j.get('est_hours', 0) > DL:
        state.append(j['id'] + ': SKIPPED (would exceed credit deadline)'); continue
    t0 = time.time(); state.append(j['id'] + ': started'); write_state()
    with open(f"warp_ops/results/{j['id']}.log", 'a') as lg:
        rc = subprocess.call(j['cmd'], shell=True, stdout=lg, stderr=subprocess.STDOUT)
    state[-1] = f"{j['id']}: exit {rc} in {(time.time() - t0) / 60:.1f} min"
    if rc == 0: open(done, 'w').write(str(time.time()))
    else: write_state(); break
    write_state()
write_state()
