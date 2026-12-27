#!/usr/bin/env python3
"""Gera viento.json: vento por ponto das trilhas de El Chaltén.

Uso:
  python3 tools/viento.py --saida viento.json
  python3 tools/viento.py --celulas [--coords coordinates.om]   refaz celulas_icon.json

Dados: Open-Meteo no S3 (ECMWF IFS 9 km e DWD ICON global 13 km) e METAR do SAWC.
"""
import argparse, datetime as dt, json, math, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
PONTOS = os.path.join(AQUI, 'pontos.json')
CELULAS = os.path.join(AQUI, 'celulas_icon.json')
S3 = 'openmeteo/'
HTTP = 'https://openmeteo.s3.amazonaws.com/'
METAR = 'https://aviationweather.gov/api/data/metar?ids=SAWC&format=json'
MODELOS = {'ECMWF': 'ecmwf_ifs', 'ICON': 'dwd_icon_global_native'}
SUP = ['wind_gusts_10m', 'wind_u_component_10m', 'wind_v_component_10m', 'temperature_2m']
NIVEIS = [900, 850, 800, 700]
ALT = [f'{v}_{l}hPa' for l in NIVEIS
       for v in ('wind_u_component', 'wind_v_component', 'geopotential_height')]
N = 72                # horas
UTC3 = 3 * 3600       # hora local = UTC-3, fixo
GRADIENTE = 0.0065    # °C por metro
RUN_MAX_H = 36        # rodada mais velha que isso conta como modelo fora do ar


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def tentar(f, vezes=3, espera=1.0):
    """Repete em caso de erro; arquivo inexistente não se repete."""
    for i in range(vezes):
        try:
            return f()
        except FileNotFoundError:
            raise
        except Exception as e:
            if i == vezes - 1:
                raise
            log(f'tentativa {i + 1} falhou: {type(e).__name__}: {e}')
            time.sleep(espera * (i + 1))


def baixar_json(url):
    def f():
        r = urllib.request.Request(url, headers={'User-Agent': 'viento-json/1'})
        with urllib.request.urlopen(r, timeout=10) as h:
            return json.load(h)
    return tentar(f)


_fs = None


def fs():
    global _fs
    if _fs is None:
        import fsspec
        _fs = fsspec.filesystem('s3', anon=True, client_kwargs={'region_name': 'us-west-2'},
                                config_kwargs={'connect_timeout': 5, 'read_timeout': 10,
                                               'max_pool_connections': 32})
    return _fs


def abrir(caminho):
    import omfiles
    return omfiles.OmFileReader.from_fsspec(fs(), S3 + caminho)


# ---------- geometria ----------

def dist_km(la1, lo1, la2, lo2):
    a, b = np.radians(la1), np.radians(la2)
    h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def celulas_o1280(la, lo, k=4):
    """k células mais próximas na grade gaussiana reduzida O1280: [[índice, km], ...]"""
    r0 = int((90 - la) * 2560.5 / 180 - 0.75)
    acum = lambda r: 2 * r * r + 18 * r      # células antes da linha r (hemisfério norte)
    sai = []
    for r in range(r0 - 3, r0 + 5):
        lat = 90 - (r + 0.75) * 180 / 2560.5   # latitude gaussiana (aprox. < 0,001°)
        n = 4 * min(r, 2559 - r) + 20
        ini = acum(r) if r < 1280 else 2 * acum(1280) - acum(2560 - r)
        for d in range(-3, 5):
            c = (int(lo % 360 / 360 * n) + d) % n
            sai.append((float(dist_km(la, lo, lat, c * 360 / n)), ini + c))
    return [[i, round(d, 3)] for d, i in sorted(sai)[:k]]


def refazer_celulas(pontos, coords=None):
    """Calcula células e alturas dos dois modelos (baixa ~18 MB de coordenadas do ICON)."""
    if coords:
        import omfiles
        c = omfiles.OmFileReader(coords)
    else:
        c = abrir('data/dwd_icon_global_native/static/coordinates.om')
    lat = np.ravel(c.get_child_by_name('lat')[:, :]).astype(float)
    lon = np.ravel(c.get_child_by_name('lon')[:, :]).astype(float)
    hs = {m: abrir(f'data/{d}/static/HSURF.om') for m, d in MODELOS.items()}
    sai = {}
    for p in pontos:
        d = dist_km(p['lat'], p['lon'], lat, lon)
        ic = [[int(i), round(float(d[i]), 3)] for i in np.argsort(d)[:4]]
        cel = {'ICON': ic, 'ECMWF': celulas_o1280(p['lat'], p['lon'])}
        for m, lista in cel.items():      # [índice, km, altura do modelo]
            for x in lista:
                x.append(round(float(np.ravel(hs[m][0:1, x[0]:x[0] + 1])[0]), 1))
        sai[p['id']] = {'lat': p['lat'], 'lon': p['lon'], **cel}
    return sai


def ler_celulas(pontos):
    """Lê as células salvas; se algum ponto mudou, recalcula na hora."""
    try:
        with open(CELULAS, encoding='utf-8') as f:
            c = json.load(f)
        if all(c[p['id']]['lat'] == p['lat'] and c[p['id']]['lon'] == p['lon'] for p in pontos):
            return c
    except (OSError, KeyError, ValueError):
        pass
    log('celulas_icon.json não bate com pontos.json: recalculando (rode --celulas e salve)')
    return tentar(lambda: refazer_celulas(pontos))


# ---------- leitura dos modelos ----------

def pedacos(h0, n, ct):
    """Divide n horas a partir de h0 (horas desde 1970) em (chunk, início, fim)."""
    sai = []
    while n > 0:
        ch, off = divmod(h0, ct)
        m = min(n, ct - off)
        sai.append((ch, off, off + m))
        h0 += m
        n -= m
    return sai


def ler_serie(modelo, var, indices, h0, ct, n=N):
    """Série horária por célula: {índice: array(n)}. O que não existe fica NaN."""
    partes = {i: [] for i in indices}
    for ch, a, b in pedacos(h0, n, ct):
        def ler():
            f = abrir(f'data/{modelo}/{var}/chunk_{ch}.om')
            r = {}
            for i in indices:
                x = f[0:1, i:i + 1, a:b] if len(f.shape) == 3 else f[i:i + 1, a:b]
                x = np.ravel(x).astype(float)
                r[i] = np.concatenate([x, np.full(b - a - len(x), np.nan)])
            return r
        try:
            r = tentar(ler)
        except FileNotFoundError:
            log(f'{modelo}/{var}: chunk {ch} não existe, horas ficam vazias')
            r = {i: np.full(b - a, np.nan) for i in indices}
        for i in indices:
            partes[i].append(r[i])
    return {i: np.concatenate(x) for i, x in partes.items()}


def ler_modelo(nome, celulas, h0, agora):
    """Lê um modelo. Devolve (rodada, dados[var][índice], tem_altitude)."""
    pasta = MODELOS[nome]
    meta = baixar_json(f'{HTTP}data/{pasta}/static/meta.json')
    run, ct = meta['last_run_initialisation_time'], meta['chunk_time_length']
    if meta['temporal_resolution_seconds'] != 3600:
        raise ValueError('a série não é horária')
    if agora - run > RUN_MAX_H * 3600:
        raise ValueError(f'rodada velha: {iso(run)}')
    idx = sorted({c[0] for p in celulas.values() for c in p[nome]})
    vs = SUP + (ALT if nome == 'ICON' else [])
    with ThreadPoolExecutor(len(vs)) as ex:
        fut = {v: ex.submit(ler_serie, pasta, v, idx, h0, ct) for v in vs}
    dados = {v: fut[v].result() for v in SUP}      # erro aqui derruba só este modelo
    for v in SUP:
        if all(np.isnan(x).all() for x in dados[v].values()):
            raise ValueError(f'{v} sem nenhum dado')
    alt = nome == 'ICON'
    try:
        dados.update({v: fut[v].result() for v in vs[len(SUP):]})
    except Exception as e:                          # sem altitude, a superfície ainda serve
        log(f'{nome}: vento em altitude falhou: {e}')
        alt = False
    return run, dados, alt


# ---------- contas ----------

def limpar(x, lo, hi):
    x = np.asarray(x, float)
    return np.where((x >= lo) & (x <= hi), x, np.nan)


def idw(valores, km):
    """Média pelo inverso da distância (células x horas), ignorando células vazias."""
    v = np.asarray(valores, float)
    w = 1 / np.maximum(np.asarray(km, float), 0.1)[:, None] * ~np.isnan(v)
    s = w.sum(0)
    return np.where(s > 0, np.nansum(v * w, 0) / np.where(s > 0, s, 1), np.nan)


def media(*xs):
    """Média entre modelos, usando os que existem."""
    v = np.array(xs, float)
    n = (~np.isnan(v)).sum(0)
    return np.where(n > 0, np.nansum(v, 0) / np.maximum(n, 1), np.nan)


def vento(dados, cels, sufixo):
    """(velocidade km/h, u, v) no ponto; velocidade e componentes em separado."""
    u = np.array([dados['wind_u_component_' + sufixo][c[0]] for c in cels]) * 3.6
    v = np.array([dados['wind_v_component_' + sufixo][c[0]] for c in cels]) * 3.6
    vel = limpar(np.hypot(u, v), 0, 300)
    ruim = np.isnan(vel)
    km = [c[1] for c in cels]
    return idw(vel, km), idw(np.where(ruim, np.nan, u), km), idw(np.where(ruim, np.nan, v), km)


def superficie(dados, cels, el):
    km = [c[1] for c in cels]
    raj = idw(limpar(np.array([dados['wind_gusts_10m'][c[0]] for c in cels]) * 3.6, 0, 300), km)
    vel, u, v = vento(dados, cels, '10m')
    # leva a temperatura da altura da célula até a do ponto
    t = [limpar(dados['temperature_2m'][c[0]], -80, 60) + (c[2] - el) * GRADIENTE for c in cels]
    return {'g': raj, 'w': vel, 'u': u, 'v': v, 'T': idw(t, km)}


def vertical(alturas, valores, el):
    """Interpola níveis x horas até a altura el; fora da faixa usa o nível extremo."""
    h, v = np.asarray(alturas, float), np.asarray(valores, float)
    sai = np.full(h.shape[1], np.nan)
    for t in range(h.shape[1]):
        ok = ~np.isnan(h[:, t]) & ~np.isnan(v[:, t])
        if ok.all():
            o = np.argsort(h[:, t])
            sai[t] = np.interp(el, h[o, t], v[o, t])
    return sai


def altitude(dados, cels, el):
    """Vento livre do ICON na altura do ponto: (velocidade, u, v)."""
    km = [c[1] for c in cels]
    niv = [vento(dados, cels, f'{l}hPa') for l in NIVEIS]
    h = [idw(limpar([dados[f'geopotential_height_{l}hPa'][c[0]] for c in cels], -500, 6000), km)
         for l in NIVEIS]
    return tuple(vertical(h, [x[k] for x in niv], el) for k in range(3))


def lista(x):
    return [None if math.isnan(i) else int(math.floor(i + 0.5)) for i in x]


def direcao(u, v):
    d = np.degrees(np.arctan2(-u, -v)) % 360
    return [None if x is None else x % 360 for x in lista(np.where(np.hypot(u, v) < 1e-6, np.nan, d))]


def ponto(p, cel, modelos):
    """Junta os modelos num ponto. modelos: {nome: (run, dados, tem_altitude)}"""
    nada = {k: np.full(N, np.nan) for k in 'gwuvT'}
    s = {m: superficie(modelos[m][1], cel[m], p['el']) if m in modelos else nada for m in MODELOS}
    e, i = s['ECMWF'], s['ICON']
    g, w, u, v, T = (media(e[k], i[k]) for k in 'gwuvT')
    r = {}
    if p['el'] > 1000:
        z = np.full(N, np.nan)
        if 'ICON' in modelos and modelos['ICON'][2]:
            z, zu, zv = altitude(modelos['ICON'][1], cel['ICON'], p['el'])
            # onde vale o vento de altitude, vale também a direção dele
            usa = ~np.isnan(z) & (np.isnan(w) | (z > w))
            u, v = np.where(usa, zu, u), np.where(usa, zv, v)
        g, w = np.fmax(g, 1.4 * z), np.fmax(w, z)
        r['z'] = lista(z)
    return {'g': lista(g), 'w': lista(w), 'd': direcao(u, v), 'T': lista(T),
            'a': lista(e['g']), 'b': lista(i['g']), **r}


# ---------- METAR ----------

def iso(seg):
    return dt.datetime.fromtimestamp(seg, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def ler_metar(js, base):
    """Converte a resposta da aviationweather para o formato da página."""
    def num(x, lo, hi, f=1.0):
        try:
            x = float(x) * f
        except (TypeError, ValueError):       # falta, ou "VRB"
            return None
        return int(math.floor(x + 0.5)) if lo <= x <= hi else None
    sai = []
    for m in js or []:
        w = num(m.get('wspd'), 0, 300, 1.852)
        d = num(m.get('wdir'), 0, 360) if w else None      # calmo não tem direção
        sai.append({'id': m['icaoId'], 'n': 'Aeropuerto El Calafate',
                    'km': int(round(float(dist_km(base['lat'], base['lon'], m['lat'], m['lon'])))),
                    't': iso(m['obsTime']), 'w': w, 'g': num(m.get('wgst'), 0, 300, 1.852),
                    'd': None if d is None else d % 360, 'T': num(m.get('temp'), -80, 60)})
    return sai[:1]


# ---------- principal ----------

def gerar(agora=None):
    """Monta o JSON; levanta RuntimeError se os dois modelos falharem."""
    agora = int(agora or time.time())
    with open(PONTOS, encoding='utf-8') as f:
        pontos = json.load(f)
    cel = ler_celulas(pontos)
    dia = (agora - UTC3) // 86400 * 86400        # 00:00 local, contado como se fosse UTC
    h0 = (dia + UTC3) // 3600
    with ThreadPoolExecutor(3) as ex:
        fm = {m: ex.submit(ler_modelo, m, cel, h0, agora) for m in MODELOS}
        fo = ex.submit(lambda: ler_metar(baixar_json(METAR), pontos[0]))
    modelos, obs = {}, []
    for m, f in fm.items():
        try:
            modelos[m] = f.result()
        except Exception as e:
            log(f'modelo {m} falhou: {type(e).__name__}: {e}')
    try:
        obs = fo.result()
    except Exception as e:
        log(f'METAR falhou: {type(e).__name__}: {e}')
    if not modelos:
        raise RuntimeError('os dois modelos falharam; nada foi gravado')
    return {'v': 1, 'gen': iso(agora),
            'runs': {m: iso(modelos[m][0]) if m in modelos else None for m in MODELOS},
            't0': iso(dia)[:16], 'n': N,
            'p': {p['id']: ponto(p, cel[p['id']], modelos) for p in pontos}, 'obs': obs}


def gravar(caminho, texto):
    with open(caminho + '.tmp', 'w', encoding='utf-8') as f:
        f.write(texto)
    os.replace(caminho + '.tmp', caminho)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--saida', default='viento.json')
    a.add_argument('--celulas', action='store_true', help='refaz celulas_icon.json')
    a.add_argument('--coords', help='cópia local de coordinates.om (só com --celulas)')
    a = a.parse_args()
    if a.celulas:
        with open(PONTOS, encoding='utf-8') as f:
            c = refazer_celulas(json.load(f), a.coords)
        gravar(CELULAS, '{\n' + ',\n'.join(f'{json.dumps(k)}:{json.dumps(v)}' for k, v in c.items()) + '\n}\n')
        return 0
    try:
        js = gerar()
    except RuntimeError as e:
        log(e)
        return 1
    gravar(a.saida, json.dumps(js, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    log(f'{a.saida}: {os.path.getsize(a.saida)} bytes, rodadas {js["runs"]}, obs {len(js["obs"])}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
