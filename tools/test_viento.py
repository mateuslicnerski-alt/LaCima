"""Testes sem rede: python3 -m unittest discover -s tools"""
import json, os, sys, tempfile, unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viento as V

AGORA = 1798401600      # 2026-12-27 20:00 UTC = 17:00 local
RUN = AGORA - 8 * 3600
METAR = [{'icaoId': 'SAWC', 'obsTime': 1798401540, 'temp': 20, 'wdir': 240, 'wspd': 27,
          'lat': -50.284, 'lon': -72.052}]
with open(V.PONTOS, encoding='utf-8') as f:
    PONTOS = json.load(f)
with open(V.CELULAS, encoding='utf-8') as f:
    CEL = json.load(f)


def modelo(nome, gust=20., u=10., v=0., t=10., zu=30., zv=0.):
    """Dados falsos constantes, em m/s."""
    idx = {c[0] for p in CEL.values() for c in p[nome]}
    val = dict(zip(V.SUP, (gust, u, v, t)))
    if nome == 'ICON':
        for l, h in zip(V.NIVEIS, (900, 1400, 1900, 3000)):
            val[f'wind_u_component_{l}hPa'] = zu
            val[f'wind_v_component_{l}hPa'] = zv
            val[f'geopotential_height_{l}hPa'] = h
    return RUN, {k: {i: np.full(V.N, float(x)) for i in idx} for k, x in val.items()}, nome == 'ICON'


def gerar(modelos, metar=METAR):
    def ler(nome, *_):
        if nome not in modelos:
            raise OSError('fora do ar')
        return modelos[nome]

    def baixar(_):
        if isinstance(metar, Exception):
            raise metar
        return metar
    with mock.patch.object(V, 'ler_modelo', ler), mock.patch.object(V, 'baixar_json', baixar), \
            mock.patch.object(V, 'log'):
        return V.gerar(AGORA)


class Contas(unittest.TestCase):
    def test_idw(self):
        self.assertAlmostEqual(V.idw([[10], [40]], [1, 2])[0], 20)
        self.assertAlmostEqual(V.idw([[10], [np.nan]], [1, 2])[0], 10)
        self.assertTrue(np.isnan(V.idw([[np.nan]], [1])[0]))

    def test_celulas_opostas_nao_se_anulam(self):
        d = {'wind_u_component_10m': {1: np.array([10.]), 2: np.array([-10.])},
             'wind_v_component_10m': {1: np.array([0.]), 2: np.array([0.])}}
        vel, u, _ = V.vento(d, [[1, 5, 0], [2, 5, 0]], '10m')
        self.assertAlmostEqual(vel[0], 36)
        self.assertAlmostEqual(u[0], 0)

    def test_direcao(self):
        # u>0 sopra para leste, então vem do oeste
        self.assertEqual(V.direcao(np.array([1., 0, -1, 0, 0]), np.array([0., -1, 0, 1, 0])),
                         [270, 0, 90, 180, None])

    def test_vertical(self):
        h, v = [[900], [1400], [1900], [3000]], [[10], [20], [30], [40]]
        for el, certo in ((1150, 15), (500, 10), (5000, 40)):
            self.assertAlmostEqual(V.vertical(h, v, el)[0], certo)

    def test_limites(self):
        self.assertEqual(V.lista(V.limpar([-1, 0, 300, 301], 0, 300)), [None, 0, 300, None])

    def test_grade_o1280(self):
        c = V.celulas_o1280(-49.3315, -72.8863)
        self.assertEqual(c, [x[:2] for x in CEL['vila']['ECMWF']])

    def test_celulas_batem_com_pontos(self):
        for p in PONTOS:
            self.assertEqual((CEL[p['id']]['lat'], CEL[p['id']]['lon']), (p['lat'], p['lon']))
            self.assertEqual([len(CEL[p['id']][m]) for m in V.MODELOS], [4, 4])


class Chunks(unittest.TestCase):
    def test_pedacos(self):
        self.assertEqual(V.pedacos(250, 72, 253), [(0, 250, 253), (1, 0, 69)])
        self.assertEqual(V.pedacos(253, 72, 253), [(1, 0, 72)])
        self.assertEqual(V.pedacos(5, 12, 5), [(1, 0, 5), (2, 0, 5), (3, 0, 2)])

    def test_costura_e_fim_antecipado(self):
        class Falso:
            shape = (1, 9, 253)

            def __init__(self, ch):
                self.d = np.broadcast_to(np.arange(253) + ch * 253., self.shape)

            def __getitem__(self, k):
                return self.d[k]

        def abrir(c):
            ch = int(c.split('_')[-1][:-3])
            if ch > 1:
                raise FileNotFoundError(c)
            return Falso(ch)
        with mock.patch.object(V, 'abrir', abrir), mock.patch.object(V, 'log'):
            np.testing.assert_array_equal(V.ler_serie('m', 'v', [3], 250, 253)[3], np.arange(250, 322))
            r = V.ler_serie('m', 'v', [3], 500, 253)[3]
        self.assertEqual(r[5], 505)
        self.assertTrue(np.isnan(r[6:]).all())
        self.assertEqual(len(r), V.N)


class Json(unittest.TestCase):
    def test_dois_modelos_e_altitude(self):
        j = gerar({'ECMWF': modelo('ECMWF', gust=10), 'ICON': modelo('ICON', gust=20)})
        self.assertEqual((j['t0'], j['n']), ('2026-12-27T00:00', 72))
        vila, tres = j['p']['vila'], j['p']['tres']
        self.assertEqual([vila[k][0] for k in 'abgw'], [36, 72, 54, 36])
        self.assertNotIn('z', vila)
        self.assertEqual([tres[k][0] for k in 'zgw'], [108, 151, 108])     # 1,4 x 108
        for p in j['p'].values():
            self.assertTrue(all(len(x) == 72 for x in p.values()))
        self.assertLess(len(json.dumps(j)), 60000)

    def test_altitude_fraca_nao_reduz(self):
        j = gerar({'ICON': modelo('ICON', gust=20, zu=0, zv=2)})
        t = j['p']['tres']
        self.assertEqual([t[k][0] for k in 'zgwd'], [7, 72, 36, 270])

    def test_sem_um_modelo(self):
        j = gerar({'ECMWF': modelo('ECMWF')}, metar=OSError('x'))
        t = j['p']['tres']
        self.assertIsNone(j['runs']['ICON'])
        self.assertEqual([t[k][0] for k in 'agbz'], [72, 72, None, None])
        self.assertEqual(j['obs'], [])
        j = gerar({'ICON': modelo('ICON')})
        self.assertIsNone(j['runs']['ECMWF'])
        self.assertEqual([j['p']['vila'][k][0] for k in 'abg'], [None, 72, 72])

    def test_sem_nenhum_modelo(self):
        with tempfile.TemporaryDirectory() as d:
            s = os.path.join(d, 'viento.json')
            with mock.patch.object(V, 'gerar', side_effect=RuntimeError('x')), \
                    mock.patch.object(V, 'log'), mock.patch.object(sys, 'argv', ['v', '--saida', s]):
                self.assertEqual(V.main(), 1)
            self.assertFalse(os.path.exists(s))
        with self.assertRaises(RuntimeError):
            gerar({})


class Metar(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(V.ler_metar(METAR, PONTOS[0]), [
            {'id': 'SAWC', 'n': 'Aeropuerto El Calafate', 'km': 122, 't': '2026-12-27T19:59:00Z',
             'w': 50, 'g': None, 'd': 240, 'T': 20}])

    def test_vrb_e_rajada(self):
        o = V.ler_metar([{**METAR[0], 'wdir': 'VRB', 'wgst': 40}], PONTOS[0])[0]
        self.assertEqual((o['d'], o['g']), (None, 74))

    def test_vazio(self):
        self.assertEqual(V.ler_metar([], PONTOS[0]), [])


if __name__ == '__main__':
    unittest.main()
