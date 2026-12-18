# LaCima · Balcão El Chaltén

Site estático do balcão da recepção: trilhas, vento ao vivo (média ECMWF + GFS via Open-Meteo), transfers, ônibus e contatos, em PT/ES/EN/FR/DE/IT.

Endereço: https://mateuslicnerski-alt.github.io/LaCima/

- Abre em qualquer navegador, sem login. No celular, "Adicionar à tela inicial" instala como app.
- Depois da primeira visita funciona sem internet (service worker em `sw.js`); o vento mostra a última leitura salva.
- `index.html` é gerado a partir do app de balcão do Claude (não edite à mão: as mudanças se perdem na próxima geração).
