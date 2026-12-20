"""
Un archivo por algoritmo, cada uno con los experimentos de su responsable. SOLO datos, nada de lógica:

    ALGORITMO      nombre del archivo de algoritmos/ ("sarsa", "qlearning", "montecarlo"...)
    EXPERIMENTOS   {parámetro: {"valores": [...], "base": {...}}}
                   se prueba cada valor con todo lo demás fijo; "base" (opcional) cambia algo de comun.BASE
                   (solo gamma, tau y politica: el resto está fijado para todos en comun.FIJOS)
    FINAL          lo que cambia de comun.BASE en la configuración final elegida (para comparar algoritmos)

Se lanzan con   python experimentos/lanzar.py sarsa    y se dibujan con   python experimentos/graficar.py
"""
