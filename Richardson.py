#!/home/alejandro/pyenv/bin/python3
###!/usr/bin/env /usr/local/bin/python3

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re
import argparse
from scipy.optimize import curve_fit  

def cargar_configuracion(ruta):
    config = {
        'campos': [],
        'dimension': 3,
        'tamano_dominio': 1.0,
        'casos': []
    }
    
    if not os.path.exists(ruta):
        print(f"Error crítico: No se encontró el archivo de configuración en la ruta: '{ruta}'")
        return None

    leyendo_casos = False
    with open(ruta, 'r') as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith('#'):
                continue
            
            if linea.upper().startswith('[CASOS]'):
                leyendo_casos = True
                continue
            
            if leyendo_casos:
                partes = [p.strip() for p in linea.split('|')]
                # Ahora acepta 3 argumentos (Caso | Ruta_Celdas | Directorio_Probes)
                if len(partes) == 3:
                    config['casos'].append((partes[0], partes[1], partes[2]))
                else:
                    print(f"[!] Advertencia: Línea ignorada en [CASOS] por no tener exactamente 3 parámetros: {linea}")
            else:
                if '=' in linea:
                    clave, valor = [x.strip() for x in linea.split('=', 1)]
                    clave = clave.upper()
                    
                    if clave == 'CAMPOS':
                        config['campos'] = [c.strip() for c in valor.split(',') if c.strip()]
                    elif clave == 'DIMENSION':
                        config['dimension'] = int(valor)
                    elif clave == 'TAMANO_DOMINIO':
                        config['tamano_dominio'] = float(valor)
    return config

def obtener_promedio_celdas(ruta_archivo):
    celdas = []
    try:
        with open(ruta_archivo, 'r') as f:
            for linea in f:
                match = re.search(r'out of (\d+)', linea)
                if match:
                    celdas.append(int(match.group(1)))
    except FileNotFoundError:
        print(f"    [!] Error: Archivo de celdas '{ruta_archivo}' no encontrado.")
        return None
    
    if not celdas:
        print(f"    [!] Error: No se detectó el patrón 'out of' en '{ruta_archivo}'.")
        return None
    
    avg_celdas = np.mean(celdas)
    print(f"    -> Promedio de celdas: {avg_celdas:.1f}")
    return avg_celdas

def calcular_dx(N_avg, dimension, tamano_dominio):
    if dimension == 1:
        return tamano_dominio / N_avg
    elif dimension == 2:
        return np.sqrt(tamano_dominio / N_avg)
    elif dimension == 3:
        return np.cbrt(tamano_dominio / N_avg)
    else:
        raise ValueError("La dimensión debe ser 1, 2 o 3.")

def leer_probe_openfoam(ruta, es_vector=False):
    datos = []
    with open(ruta, 'r') as f:
        for linea in f:
            if linea.startswith('#') or not linea.strip():
                continue
            if es_vector:
                linea = linea.replace('(', '').replace(')', '')
            valores = [float(x) for x in linea.split()]
            if valores:
                datos.append(valores)
    return pd.DataFrame(datos)

def procesar_campo(campo, ruta_archivo_celdas,name_probes):
    # Extrae el directorio base de la ruta configurada (ej. ./cavity_1000U/postProcessing)
    ruta_base = os.path.dirname(ruta_archivo_celdas)
    ruta = os.path.join(ruta_base, name_probes, f'{campo}.txt')
    
    num_probes = 0
    es_vector = False
    
    try:
        with open(ruta, 'r') as f:
            for linea in f:
                if linea.startswith('# Probe'):
                    num_probes += 1
                elif not linea.startswith('#') and linea.strip():
                    if '(' in linea or ')' in linea:
                        es_vector = True
                    break
        if num_probes == 0:
            with open(ruta, 'r') as f:
                for linea in f:
                    if not linea.startswith('#') and linea.strip():
                        linea_limpia = linea.replace('(', '').replace(')', '')
                        columnas_datos = len(linea_limpia.split()) - 1
                        num_probes = columnas_datos // 3 if es_vector else columnas_datos
                        break
    except FileNotFoundError:
        print(f"    [!] Archivo no encontrado: {ruta}")
        return None, "-"

    df_raw = leer_probe_openfoam(ruta, es_vector=es_vector)
    tiempo = df_raw.iloc[:, 0]

    unidad = " "
    if campo.lower() in ["p", "pmean"]:
        unidad = "m²/s²"
        symbol = "P"
    elif campo.lower() in ["u", "umean"]:
        unidad = "m/s"
        symbol = "U"
    elif campo.lower() in ["alpha.water", "alpha_water"]:
        unidad = ''
        symbol = r'$\alpha$'
    elif campo.lower() in ["tmean", "t", "tprime2mean"]:
        unidad = 'K'
        symbol = "T"

    df_final = pd.DataFrame({'Tiempo': tiempo})

    for i in range(num_probes):
        if es_vector:
            col_start = 1 + (i * 3)
            ux = df_raw.iloc[:, col_start]
            uy = df_raw.iloc[:, col_start + 1]
            uz = df_raw.iloc[:, col_start + 2]
            valores_probe = np.sqrt(ux**2 + uy**2 + uz**2)
        else:
            valores_probe = df_raw.iloc[:, i + 1]
        
        col_name = f'Sensor{i+1} [{unidad}]'
        df_final[col_name] = valores_probe
        
    return df_final, unidad, symbol

def ajustar_richardson(dx_arr, val_arr):
    """
    Realiza la extrapolación matemática estricta usando el modelo de error:
    f(dx) = f0 + C * (dx^p)
    """
    
    idx = np.argsort(dx_arr)
    dx_s = dx_arr[idx]
    val_s = val_arr[idx]
    
    if len(dx_s) == 2:
        
        p_fit = 2.0
        r = dx_s[1] / dx_s[0]
        f0_fit = val_s[0] + (val_s[0] - val_s[1]) / (r**p_fit - 1)
        C_fit = (val_s[0] - f0_fit) / (dx_s[0]**p_fit)
        return f0_fit, C_fit, p_fit
    else:
        
        def modelo_richardson(dx, f0, C, p):
            return f0 + C * (dx**p)
        
        
        f0_guess = val_s[0]
        p_guess = 2.0
        C_guess = (val_s[1] - val_s[0]) / (dx_s[1]**p_guess - dx_s[0]**p_guess + 1e-8)
        
        try:
            # Ajuste de curvas no lineales restringiendo 'p' a valores físicos lógicos (0.5 a 4.5)
            popt, _ = curve_fit(modelo_richardson, dx_s, val_s, 
                                p0=[f0_guess, C_guess, p_guess],
                                bounds=([-np.inf, -np.inf, 0.5], [np.inf, np.inf, 4.5]),
                                maxfev=5000)
            return popt[0], popt[1], popt[2]
        except Exception:
            
            A = np.vstack([np.ones_like(dx_s), dx_s**2]).T
            f0_fit, C_fit = np.linalg.lstsq(A, val_s, rcond=None)[0]
            return f0_fit, C_fit, 2.0

def graficar_richardson(field_casos, dx_list, nombres_casos, campo, unidad, symbol):
       
    dx_arr = np.array(dx_list, dtype=float)
    columnas_sensores = [col for col in field_casos[0].columns if col != 'Tiempo']
    num_sensores = len(columnas_sensores)
    
    colores = ['r', 'g', 'b', 'c', 'k', 'm', 'olive', 'orange', 'purple']
    estilos = ['--', '-.', '-', ':', '--', '-.', '-', ':', '--']
    
    columnas_grid = 4
    filas_grid = int(np.ceil(num_sensores / columnas_grid))
    
    fig_evol, axes_evol = plt.subplots(filas_grid, columnas_grid, figsize=(14, 3 * filas_grid),sharey=True)
    fig_evol.suptitle(f'Evolución Temporal: {campo}', fontsize=15, fontweight='bold')
    axes_evol_flat = axes_evol.flatten() if num_sensores > 1 else [axes_evol]
    
    fig_malla, axes_malla = plt.subplots(filas_grid, columnas_grid, figsize=(14, 3 * filas_grid),sharey=True)
    fig_malla.suptitle(f'Extrapolación de Richardson: {campo}', fontsize=15, fontweight='bold')
    axes_malla_flat = axes_malla.flatten() if num_sensores > 1 else [axes_malla]
    
    print(f"Variable: {campo}")
    for i, col_name in enumerate(columnas_sensores):
        ax_e = axes_evol_flat[i]
        ax_m = axes_malla_flat[i]
        
        ultimos_valores = []
        for j in range(len(field_casos)):
            t = field_casos[j]['Tiempo']
            v = field_casos[j][col_name]
            dx = dx_list[j]
            
            ax_e.plot(t, v, label=rf'$\Delta x = {dx:.3e}$', 
                      color=colores[j % len(colores)], linestyle=estilos[j % len(estilos)])
            
            ultimo_val = v.iloc[-1]
            ultimos_valores.append(ultimo_val)
            
            ax_m.scatter(dx, ultimo_val, color=colores[j % len(colores)], s=20, zorder=5)
        
        
        val_arr = np.array(ultimos_valores, dtype=float)
        f0, C, p_app = ajustar_richardson(dx_arr, val_arr)
        
        print(f" Sensor {i+1} | Valor Extrapolado: {f0:.5f} {unidad}")
        
        
        dx_fit = np.linspace(0, max(dx_arr) * 1.1, 100)
        val_fit = f0 + C * (dx_fit ** p_app)
        
        ax_m.plot(dx_fit, val_fit, color='purple', linestyle=':', alpha=0.8)
        ax_m.scatter(0, f0, color='darkviolet', marker='o', s=20, zorder=6)
        
        # Formateo visual de gráficas
        ax_e.set_title(col_name, fontsize=11)
        ax_e.set_xlabel('Tiempo [s]', fontsize=9)
        ax_e.set_ylabel(f'{symbol} [{unidad}]', fontsize=9)
        ax_e.ticklabel_format(style='plain', axis='y', useOffset=False)
        ax_e.tick_params(labelleft=True)
        ax_e.grid(True, alpha=0.6)
        if i == 0: ax_e.legend(loc='best', fontsize=7)
            
        ax_m.set_title(col_name, fontsize=11)
        ax_m.set_xlabel(r'$\Delta x$', fontsize=9)
        ax_m.set_ylabel(f'Valor Aproximado [{unidad}]', fontsize=9)
        ax_m.ticklabel_format(style='plain', axis='y', useOffset=False) 
        ax_m.ticklabel_format(style='sci', axis='x', scilimits=(0,0), useMathText=True) 
        ax_m.tick_params(labelleft=True)
        ax_m.grid(True, alpha=0.6)
        ax_m.set_xlim(0, max(dx_arr) * 1.2)
        if i == 0: ax_m.legend([rf'$\Delta x = {dx:.3e}$' for dx in dx_arr] + [f'Modelo Richardson'], loc='best', fontsize=7)
    print("---------------------------------------------------")

    for idx in range(num_sensores, len(axes_evol_flat)):
        fig_evol.delaxes(axes_evol_flat[idx])
        fig_malla.delaxes(axes_malla_flat[idx])
        
    fig_evol.tight_layout()
    fig_malla.tight_layout()
    plt.show()


def graficar_evolucion_temporal(field_casos, dx_list, nombres_casos, campo, unidad, symbol):
    dx_arr = np.array(dx_list, dtype=float)
    columnas_sensores = [col for col in field_casos[0].columns if col != 'Tiempo']
    num_sensores = len(columnas_sensores)
    
    colores = ['r', 'g', 'b', 'c', 'k', 'm', 'olive', 'orange', 'purple']
    estilos = ['--', '-.', '-', ':', '--', '-.', '-', ':', '--']
    
    columnas_grid = 4
    filas_grid = int(np.ceil(num_sensores / columnas_grid))
    
    fig_evol, axes_evol = plt.subplots(filas_grid, columnas_grid, figsize=(14, 3 * filas_grid), sharey=True)
    fig_evol.suptitle(f'Evolución Temporal: {campo}', fontsize=15, fontweight='bold')
    axes_evol_flat = axes_evol.flatten() if num_sensores > 1 else [axes_evol]
    
    for i, col_name in enumerate(columnas_sensores):
        ax_e = axes_evol_flat[i]
        
        for j in range(len(field_casos)):
            t = field_casos[j]['Tiempo']
            v = field_casos[j][col_name]
            dx = dx_list[j]
            
            nombre_caso = nombres_casos[j]
            ax_e.plot(t, v, label=rf'{nombre_caso}', 
                      color=colores[j % len(colores)], linestyle=estilos[j % len(estilos)])
            
        # Formateo visual de gráficas de evolución
        ax_e.set_title(col_name, fontsize=11)
        ax_e.set_xlabel('Tiempo [s]', fontsize=9)
        ax_e.set_ylabel(f'{symbol} [{unidad}]', fontsize=9)
        ax_e.ticklabel_format(style='plain', axis='y', useOffset=False)
        ax_e.tick_params(labelleft=True)
        ax_e.grid(True, alpha=0.6)
        if i == 0: ax_e.legend(loc='best', fontsize=7)

    # Eliminar ejes sobrantes si el grid es mayor que el número de sensores
    for idx in range(num_sensores, len(axes_evol_flat)):
        fig_evol.delaxes(axes_evol_flat[idx])
        
    fig_evol.tight_layout()


def graficar_extrapolacion_richardson(field_casos, dx_list, nombres_casos, campo, unidad, symbol):
    dx_arr = np.array(dx_list, dtype=float)
    columnas_sensores = [col for col in field_casos[0].columns if col != 'Tiempo']
    num_sensores = len(columnas_sensores)
    
    colores = ['r', 'g', 'b', 'c', 'k', 'm', 'olive', 'orange', 'purple']
    
    columnas_grid = 4
    filas_grid = int(np.ceil(num_sensores / columnas_grid))
    
    fig_malla, axes_malla = plt.subplots(filas_grid, columnas_grid, figsize=(14, 3 * filas_grid), sharey=True)
    fig_malla.suptitle(f'Extrapolación de Richardson: {campo}', fontsize=15, fontweight='bold')
    axes_malla_flat = axes_malla.flatten() if num_sensores > 1 else [axes_malla]
    
    print(f"Variable: {campo}")
    for i, col_name in enumerate(columnas_sensores):
        ax_m = axes_malla_flat[i]
        
        ultimos_valores = []
        for j in range(len(field_casos)):
            v = field_casos[j][col_name]
            dx = dx_list[j]
            ultimo_val = v.iloc[-1]
            ultimos_valores.append(ultimo_val)
            
            ax_m.scatter(dx, ultimo_val, color=colores[j % len(colores)], s=20, zorder=5)
        
        val_arr = np.array(ultimos_valores, dtype=float)
        f0, C, p_app = ajustar_richardson(dx_arr, val_arr)
        
        print(f" Sensor {i+1} | Valor Extrapolado: {f0:.5f} {unidad}")
        
        dx_fit = np.linspace(0, max(dx_arr) * 1.1, 100)
        val_fit = f0 + C * (dx_fit ** p_app)
        
        ax_m.plot(dx_fit, val_fit, color='purple', linestyle=':', alpha=0.8)
        ax_m.scatter(0, f0, color='darkviolet', marker='o', s=20, zorder=6)
            
        # Formateo visual de gráficas de extrapolación
        ax_m.set_title(col_name, fontsize=11)
        ax_m.set_xlabel(r'$\Delta x$', fontsize=9)
        ax_m.set_ylabel(f'Valor Aproximado [{unidad}]', fontsize=9)
        ax_m.ticklabel_format(style='plain', axis='y', useOffset=False) 
        ax_m.ticklabel_format(style='sci', axis='x', scilimits=(0,0), useMathText=True) 
        ax_m.tick_params(labelleft=True)
        ax_m.grid(True, alpha=0.6)
        ax_m.set_xlim(0, max(dx_arr) * 1.2)
        if i == 0: ax_m.legend([rf'$\Delta x = {dx:.3e}$' for dx in dx_arr] + [f'Modelo Richardson'], loc='best', fontsize=7)
    
    print("---------------------------------------------------")

    # Eliminar ejes sobrantes
    for idx in range(num_sensores, len(axes_malla_flat)):
        fig_malla.delaxes(axes_malla_flat[idx])
        
    fig_malla.tight_layout()
# ================= CÓDIGO EJECUTABLE DESDE TERMINAL ================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para cálculo exclusivo de Extrapolación de Richardson.")
    parser.add_argument('-d', '-c', '--config', type=str, default='config_richardson.txt',
                        help="Ruta o nombre del archivo .txt de configuración (Por defecto: config_richardson.txt)")
    
    args = parser.parse_args()
    
    config = cargar_configuracion(args.config)
    
    if not config or not config['campos'] or not config['casos']:
        print("Error: Estructura de configuración inválida o vacía. Proceso interrumpido.")
        exit(1)

    dx_por_caso = []
    nombres_casos = []
    
    print("\n--- CALCULANDO DELTA X EXACTO POR CASO ---")
    for nombre_carpeta, archivo_celdas, name_probes in config['casos']:
        print(f"\nAnalizando métricas del caso: {nombre_carpeta}")
        n_avg = obtener_promedio_celdas(archivo_celdas)
        if n_avg is not None:
            dx = calcular_dx(n_avg, config['dimension'], config['tamano_dominio'])
            print(f"    -> Delta x calculado: {dx:.6f}")
            dx_por_caso.append(dx)
            nombres_casos.append(nombre_carpeta)
        else:
            print("    [!] Error crítico calculando Dx. Saltando este caso.")
            dx_por_caso.append(None)
            nombres_casos.append(nombre_carpeta)

    print("\n--- INICIANDO PROCESAMIENTO DE EXTRAPOLACIÓN ---")
    for campo in config['campos']:
        field_casos = []
        dx_validos = []
        nombres_validos = []
        unidad_actual = ""
        symbol_actual = ""
        
        for idx, (nombre_carpeta, archivo_celdas, name_probes) in enumerate(config['casos']):
            if dx_por_caso[idx] is None:
                continue
            

            df_res, unidad, symbol = procesar_campo(campo, archivo_celdas, name_probes)
            
            if df_res is not None:
                field_casos.append(df_res)
                dx_validos.append(dx_por_caso[idx])
                nombres_validos.append(nombre_carpeta)
                unidad_actual = unidad
                symbol_actual = symbol
                
        # 1. Trazar siempre la evolución temporal (requiere mínimo 1 malla)
        if len(field_casos) >= 1:
            graficar_evolucion_temporal(field_casos, dx_validos, nombres_validos, campo, unidad_actual, symbol_actual)
            
        # 2. Trazar Richardson solo si hay 2 o más mallas
        if len(field_casos) >= 2:
            graficar_extrapolacion_richardson(field_casos, dx_validos, nombres_validos, campo, unidad_actual, symbol_actual)
        elif len(field_casos) == 1:
            print(f"[!] Alerta: Solo se cargó 1 malla. Se requiere un mínimo de 2 mallas para calcular Richardson en '{campo}'.")
            
        # 3. Mostrar los gráficos generados para el campo actual
        if len(field_casos) >= 1:
            plt.show()
            
    print("\nEjecución finalizada correctamente.")