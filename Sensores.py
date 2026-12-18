#!/home/alejandro/pyenv/bin/python3
###!/usr/bin/env /usr/local/bin/python3

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
import os

def cargar_configuracion(ruta):
    """
    Lee y procesa el archivo de configuración de texto plano.
    """
    config = {
        'campos': [],
        'lc': 1.0,
        'ejecutar_richardson': False,
        'campos_richardson': [],
        'ejecutar_animacion': False,
        'campo_animacion': '',
        'caso_animacion': 0,
        'perfil_animacion': 'v',
        'casos': []
    }
    
    if not os.path.exists(ruta):
        print(f"Error crítico: No se encontró el archivo de configuración '{ruta}'")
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
                if len(partes) == 2:
                    config['casos'].append((partes[0], partes[1]))
            else:
                if '=' in linea:
                    clave, valor = [x.strip() for x in linea.split('=', 1)]
                    clave = clave.upper()
                    
                    if clave == 'CAMPOS':
                        config['campos'] = [c.strip() for c in valor.split(',') if c.strip()]
                    elif clave == 'LC':
                        config['lc'] = float(valor)
                    elif clave == 'EJECUTAR_RICHARDSON':
                        config['ejecutar_richardson'] = valor.lower() in ['si', 's', 'true', 'yes', '1']
                    elif clave == 'CAMPOS_RICHARDSON':
                        config['campos_richardson'] = [c.strip() for c in valor.split(',') if c.strip()]
                    elif clave == 'EJECUTAR_ANIMACION':
                        config['ejecutar_animacion'] = valor.lower() in ['si', 's', 'true', 'yes', '1']
                    elif clave == 'CAMPO_ANIMACION':
                        config['campo_animacion'] = valor
                    elif clave == 'CASO_ANIMACION':
                        config['caso_animacion'] = int(valor) - 1  # Convertir a índice base 0
                    elif clave == 'PERFIL_ANIMACION':
                        config['perfil_animacion'] = valor.lower()
    return config

def leer_probe_openfoam(ruta, es_vector=False):
    """
    Lee un archivo probe de OpenFOAM de forma segura, ignorando comentarios
    y limpiando paréntesis si es un vector.
    """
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

def procesar_sensores(campo, name):
    """
    Procesa de forma automatizada un único campo (escalar o vector).
    Detecta automáticamente el número de sondas y adapta el eje temporal de forma flexible.
    """
    ruta = f'./postProcessing_{name}/sensores/merged_{campo}.txt'
    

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
        
        # Fallback si no hay líneas de encabezado '# Probe': contamos columnas reales de datos
        if num_probes == 0:
            with open(ruta, 'r') as f:
                for linea in f:
                    if not linea.startswith('#') and linea.strip():
                        linea_limpia = linea.replace('(', '').replace(')', '')
                        columnas_datos = len(linea_limpia.split()) - 1
                        num_probes = columnas_datos // 3 if es_vector else columnas_datos
                        break
    except FileNotFoundError:
        print(f"Error crítico: No se encontró el archivo {ruta}. Verifica la ruta o el merge previo.")
        return None, "-"

    #print(f"-> Sensores detectados: {num_probes} | Tipo: {'Vector (Magnitud)' if es_vector else 'Escalar'}")

    df_raw = leer_probe_openfoam(ruta, es_vector=es_vector)
    tiempo = df_raw.iloc[:, 0]

    # Cálculo adaptativo del eje temporal
    t_min = tiempo.min()
    t_max = tiempo.max()
    t_pad = (t_max - t_min) * 0.02 if t_max > t_min else 0.1

    # Asignación automática de unidades según el nombre del campo
    unidad = " "
    if campo.lower() in ["p", "pmean"]:
        unidad = "p [Pa]"
    elif campo.lower() in ["u", "umean"]:
        unidad = "u [m/s]"
    elif campo.lower() in ["alpha.water", "alpha_water", "alpha_watermean"]:
        unidad = r'$\alpha$'

    df_final = pd.DataFrame({'Tiempo': tiempo})
    
    # Configuración de subplots dinámicos en un grid de 4 columnas
    columnas_grid = 4
    filas_grid = int(np.ceil(num_probes / columnas_grid))
    fig, axes = plt.subplots(filas_grid, columnas_grid, figsize=(16, 3 * filas_grid))
    axes_flat = axes.flatten() if num_probes > 1 else [axes]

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
        
        ax = axes_flat[i]
        ax.plot(tiempo, valores_probe, color='b', linestyle='--')
        ax.set_title(f'Sensor {i+1}', fontsize=11)
        ax.set_xlabel('Tiempo [s]', fontsize=9)
        ax.set_ylabel(rf'{unidad}', fontsize=9)
        ax.grid(True, alpha=0.5)
        
        ax.set_xlim([t_min - t_pad, t_max + t_pad])
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

    # Eliminar subplots que queden vacíos en la última fila de la matriz
    for j in range(num_probes, len(axes_flat)):
        fig.delaxes(axes_flat[j])
        
    fig.suptitle(f'Evolución Temporal de {campo} (Caso {name})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    

    return df_final, unidad

def Richardson(field_casos, mallas_list, campo, unidad, Lc):
    """
    Análisis de Richardson garantizando de forma estricta el uso del ÚLTIMO 
    paso de tiempo (estado estabilizado) para cada mallas.
    """
    print(f"\nGenerando análisis de Richardson para el campo: {campo} (Lc = {Lc})...")
    dx_list = [Lc / float(m) for m in mallas_list]
    dx_arr = np.array(dx_list, dtype=float)
    
    columnas_sensores = [col for col in field_casos[0].columns if col != 'Tiempo']
    num_sensores = len(columnas_sensores)
    
    colores = ['r', 'g', 'b', 'c', 'k', 'm', 'olive', 'orange', 'purple']
    estilos = ['--', '-.', '-', ':', '--', '-.', '-', ':', '--']
    
    columnas_grid = 4
    filas_grid = int(np.ceil(num_sensores / columnas_grid))
    
    fig_evol, axes_evol = plt.subplots(filas_grid, columnas_grid, figsize=(16, 3 * filas_grid))
    fig_evol.suptitle(f'Evolución Temporal de {campo} - Comparativa de Mallas', fontsize=15, fontweight='bold')
    axes_evol_flat = axes_evol.flatten() if num_sensores > 1 else [axes_evol]
    
    fig_malla, axes_malla = plt.subplots(filas_grid, columnas_grid, figsize=(16, 3 * filas_grid))
    fig_malla.suptitle(f'Dependencia de Malla e Interpolación ($\\Delta x \\to 0$) para {campo}', fontsize=15, fontweight='bold')
    axes_malla_flat = axes_malla.flatten() if num_sensores > 1 else [axes_malla]
    
    for i, col_name in enumerate(columnas_sensores):
        ax_e = axes_evol_flat[i]
        ax_m = axes_malla_flat[i]
        
        ultimos_valores = []
        for j in range(len(field_casos)):
            t = field_casos[j]['Tiempo']
            v = field_casos[j][col_name]
            dx = dx_list[j]
            
            ax_e.plot(t, v, label=rf'$\Delta x = {dx:.5f}$', 
                      color=colores[j % len(colores)], linestyle=estilos[j % len(estilos)])
            
            # SELECCIÓN ESTRICTA DEL ÚLTIMO PASO DE TIEMPO (ESTABILIZADO)
            ultimo_val = v.iloc[-1]
            ultimo_t = t.iloc[-1]
            ultimos_valores.append(ultimo_val)
            
            if i == 0:  # Imprimir confirmación informativa solo para el primer sensor para no saturar terminal
                print(f"  -> [Malla {mallas_list[j]}] Punto de estabilización tomado en t = {ultimo_t:.4f} s")
            
            ax_m.scatter(dx, ultimo_val, color=colores[j % len(colores)], s=50, zorder=5)
        
        ax_m.plot(dx_list, ultimos_valores, color='gray', linestyle='-', alpha=0.3, zorder=4)
        
        val_arr = np.array(ultimos_valores, dtype=float)
        if len(dx_arr) > 1:
            grado = min(2, len(dx_arr) - 1)
            coefs = np.polyfit(dx_arr, val_arr, grado)
            val_extrapolado = np.polyval(coefs, 0)
            
            print(f"    * Extrapolación (\\Delta x -> 0) para {col_name} = {val_extrapolado:.5f} [{unidad}]")
            
            dx_fit = np.linspace(0, max(dx_arr) * 1.1, 100)
            val_fit = np.polyval(coefs, dx_fit)
            ax_m.plot(dx_fit, val_fit, color='purple', linestyle=':', alpha=0.8)
            ax_m.scatter(0, val_extrapolado, color='darkviolet', marker='X', s=120, zorder=6)
        
        ax_e.set_title(col_name, fontsize=11)
        ax_e.set_xlabel('Tiempo [s]', fontsize=9)
        ax_e.set_ylabel(f'[{unidad}]', fontsize=9)
        ax_e.grid(True, alpha=0.6)
        if i == 0: ax_e.legend(loc='best', fontsize=8)
            
        ax_m.set_title(col_name, fontsize=11)
        ax_m.set_xlabel(r'$\Delta x$ [m]', fontsize=9)
        ax_m.set_ylabel(f'Valor Estabilizado [{unidad}]', fontsize=9)
        ax_m.grid(True, alpha=0.6)
        ax_m.set_xlim(0, max(dx_arr) * 1.2)
        if i == 0: ax_m.legend([f'Malla {m}' for m in mallas_list] + ['Tendencia', 'Ajuste', 'Extrapolación'], loc='best', fontsize=7)

    for idx in range(num_sensores, len(axes_evol_flat)):
        fig_evol.delaxes(axes_evol_flat[idx])
        fig_malla.delaxes(axes_malla_flat[idx])
        
    fig_evol.tight_layout()
    fig_malla.tight_layout()
    plt.show()

def perfiles_animados(df_field, campo, unidad, eje):
    """
    Anima perfiles espaciales adaptándose de forma flexible al rango de tiempo del DataFrame.
    """
    #print(f"\n--- Animación de Perfil Espacial para {campo} (Eje: {eje.upper()}) ---")
    
    tiempo = df_field['Tiempo'].values
    t_min, t_max = tiempo.min(), tiempo.max()
    t_pad = (t_max - t_min) * 0.02 if t_max > t_min else 0.1

    fig, (ax_anim, ax_time) = plt.subplots(1, 2, figsize=(14, 6))
    coords = [0.1, 0.086, 0.071, 0.057, 0.043, 0.029, 0.014]
    
    if eje == 'v':
        cols = [f'Sensor1 [{unidad}]', f'Sensor7 [{unidad}]', f'Sensor6 [{unidad}]', 
                f'Sensor5 [{unidad}]', f'Sensor4 [{unidad}]', f'Sensor3 [{unidad}]', f'Sensor2 [{unidad}]']
        labels = [f'y={c}' for c in coords]
        ax_anim.set_xlabel(f'{campo} [{unidad}]', fontsize=12)
        ax_anim.set_ylabel('Posición y [m]', fontsize=12)
        ax_anim.set_title(f'Perfil Vertical de {campo} (x=0.057)', fontsize=14)
    elif eje == 'h':
        cols = [f'Sensor8 [{unidad}]', f'Sensor13 [{unidad}]', f'Sensor12 [{unidad}]', 
                f'Sensor11 [{unidad}]', f'Sensor4 [{unidad}]', f'Sensor10 [{unidad}]', f'Sensor9 [{unidad}]']
        labels = [f'x={c}' for c in coords]
        ax_anim.set_xlabel('Posición x [m]', fontsize=12)
        ax_anim.set_ylabel(f'{campo} [{unidad}]', fontsize=12)
        ax_anim.set_title(f'Perfil Horizontal de {campo} (y=0.057)', fontsize=14)
    else:
        print(f"Error: Opción de perfil inválida '{eje}'. Debe ser 'v' u 'h'.")
        return None

    cols_existentes = [c for c in cols if c in df_field.columns]
    if len(cols_existentes) != len(cols):
        print("Advertencia: No se encontraron los 13 sensores requeridos. Usando columnas disponibles.")
        cols = [c for c in df_field.columns if c != 'Tiempo']
        coords = list(range(len(cols)))
        labels = cols

    datos_plot = df_field[cols].values 
    v_max, v_min = np.max(datos_plot), np.min(datos_plot)
    margen = (v_max - v_min) * 0.1 if v_max != v_min else 0.1
    
    if eje == 'v':
        ax_anim.set_xlim(v_min - margen, v_max + margen)
        ax_anim.set_ylim(0, 0.1) 
        line, = ax_anim.plot([], [], 'o-', color='b', lw=2)
    else:
        ax_anim.set_xlim(0, 0.1) 
        ax_anim.set_ylim(v_min - margen, v_max + margen)
        line, = ax_anim.plot([], [], 'o-', color='r', lw=2)
        
    ax_anim.grid(True, alpha=0.7)
    time_text = ax_anim.text(0.05, 0.95, '', transform=ax_anim.transAxes, fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

    colores = ['r', 'olive', 'm', 'k', 'c', 'b', 'g', 'orange', 'purple'] 
    for i, col in enumerate(cols):
        ax_time.plot(tiempo, df_field[col], label=labels[i], color=colores[i % len(colores)], linestyle='--')
        
    ax_time.set_xlim(t_min - t_pad, t_max + t_pad)
    ax_time.set_xlabel('Tiempo [s]', fontsize=12)
    ax_time.set_ylabel(f'{campo} [{unidad}]', fontsize=12)
    ax_time.grid(True, alpha=0.7)
    ax_time.legend(loc='best', fontsize=9)
    
    vline, = ax_time.plot([], [], 'k-', lw=2)
    
    def init():
        line.set_data([], [])
        time_text.set_text('')
        vline.set_data([], [])
        return line, time_text, vline
        
    def animate(i):
        if eje == 'v':
            line.set_data(datos_plot[i, :], coords)
        else:
            line.set_data(coords, datos_plot[i, :])
        time_text.set_text(f'Tiempo: {tiempo[i]:.4f} s')
        vline.set_data([tiempo[i], tiempo[i]], ax_time.get_ylim())
        return line, time_text, vline

    step = max(1, len(tiempo) // 200)
    ani = animation.FuncAnimation(fig, animate, frames=range(0, len(tiempo), step), init_func=init, blit=True, interval=50, repeat=True)
    plt.tight_layout()
    plt.show()
    return ani


# ================= PROGRAMA PRINCIPAL TOTALMENTE AUTOMATIZADO =================

if __name__ == "__main__":
    print("Cargando variables desde config.txt")
    config = cargar_configuracion('./config.txt')
    
    if not config or not config['campos'] or not config['casos']:
        print("Error: Archivo de configuración inválido o vacío. Deteniendo ejecución.")
        exit(1)
        
    campos_a_procesar = config['campos']
    casos_config = config['casos']
    Lc = config['lc']
    
    casos_master_data = {campo: [] for campo in campos_a_procesar}
    unidades_master = {}
    Mallas_casos = [] 

    print("\n--- INICIANDO LECTURA AUTOMÁTICA DE CASOS ---")
    for malla, name in config['casos']:
            Mallas_casos.append(malla)
            for campo in campos_a_procesar:
                df_res, unidad = procesar_sensores(campo, name)
                if df_res is not None:
                    casos_master_data[campo].append(df_res)
                    unidades_master[campo] = unidad

    print("\n================ EJECUCIÓN DE ANÁLISIS CONFIGURADOS ================")

    # Bucle para ejecutar Richardson en múltiples campos secuencialmente
    if config['ejecutar_richardson']:
        print(f"\n>> Solicitud de análisis de Richardson para: {config['campos_richardson']}")
        for campo_sel in config['campos_richardson']:
            if campo_sel in casos_master_data and len(casos_master_data[campo_sel]) > 0:
                Richardson(casos_master_data[campo_sel], Mallas_casos, campo_sel, unidades_master[campo_sel], Lc)
            else:
                print(f"[!] Error: El campo '{campo_sel}' no está disponible para Richardson o no se cargó correctamente.")

    # Ejecución automática de Animación
    if config['ejecutar_animacion']:
        campo_sel = config['campo_animacion']
        caso_idx = config['caso_animacion']
        eje_sel = config['perfil_animacion']
        
        if campo_sel in casos_master_data:
            if 0 <= caso_idx < len(casos_master_data[campo_sel]):
                animacion = perfiles_animados(casos_master_data[campo_sel][caso_idx], campo_sel, unidades_master[campo_sel], eje_sel)
            else:
                print(f"[!] Error: El CASO_ANIMACION = {caso_idx + 1} está fuera de rango. Tienes {len(casos_config)} casos configurados.")
        else:
            print(f"[!] Error: No se puede animar '{campo_sel}'. No está en la lista de CAMPOS.")

    print("\nPrograma finalizado con éxito sin interactividad en terminal.")