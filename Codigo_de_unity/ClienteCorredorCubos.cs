using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

[Serializable]
public class VehiculoDto
{
    public int id;
    public float x;
    public float y;
    public float angulo;
    public string celda;
    public string tipo;
}

[Serializable]
public class SemaforoDto
{
    public string id;
    public string inter;
    public string acceso;
    public string grupo;
    public string luz;
    public float x;
    public float y;
    public float angulo;
}

[Serializable]
public class CeldaMapaDto
{
    public string id;
    public float x;
    public float y;
    public float angulo;
    public string tipo;
    public string inter;
    public string acceso;
    public bool linea_alto;
    public string grupo;
}

[Serializable]
public class MapaCorredorDto
{
    public List<CeldaMapaDto> celdas = new List<CeldaMapaDto>();
}

[Serializable]
public class MetricasDto
{
    public int activos;
    public int terminados;
    public int colisiones;
}

[Serializable]
public class EstadoSimulacionDto
{
    public int t;
    public string escenario;
    public string controlador;
    public List<VehiculoDto> vehiculos = new List<VehiculoDto>();
    public List<SemaforoDto> semaforos = new List<SemaforoDto>();
    public MetricasDto metricas;
}

public class ClienteCorredorCubos : MonoBehaviour
{
    [Header("Prefabs de vehículos 3D y variación de color")]
    public GameObject[] prefabsVehiculos;
    public bool variarColorAutomaticamente = true;
    public Color[] paletaColores = new Color[]
    {
        new Color(0.85f, 0.15f, 0.15f), // rojo
        new Color(0.15f, 0.45f, 0.85f), // azul
        new Color(0.90f, 0.90f, 0.92f), // blanco
        new Color(0.22f, 0.24f, 0.28f), // gris oscuro
        new Color(0.95f, 0.72f, 0.10f), // amarillo
        new Color(0.18f, 0.68f, 0.42f), // verde
    };
    [Tooltip("Si es true, usa una paleta fija; si es false, genera colores RGB variados")]
    public bool usarPaletaColores = true;

    [Header("Semáforos: Prefab, tamaño y offsets por color")]
    public GameObject prefabSemaforo;
    [Tooltip("Escala aplicada únicamente al Prefab del semáforo")]
    public Vector3 escalaPrefabSemaforo = Vector3.one;
    public bool mostrarSemaforos = true;
    [Tooltip("Tamaño de la esfera si no asignas Prefab Semaforo")]
    public float escalaEsferaSemaforo = 0.25f;
    [Tooltip("Offset general aplicado a la posición del semáforo")]
    public Vector3 offsetSemaforoGeneral = new Vector3(0f, 2.0f, 0f);
    [Tooltip("Rotación extra (en grados) aplicada al semáforo")]
    public Vector3 rotacionOffsetSemaforo = Vector3.zero;

    [Header("Posición relativa de cada color (espacio local del semáforo)")]
    public Vector3 offsetLuzVerde = new Vector3(0f, 0.0f, 0f);
    public Vector3 offsetLuzAmarillo = new Vector3(0f, 0.35f, 0f);
    public Vector3 offsetLuzRojo = new Vector3(0f, 0.70f, 0f);
    [Tooltip("Si es true, mueve el objeto de luz a su offset según el color actual; si es false, lo mantiene fijo en su offset")]
    public bool moverLuzSegunEstado = true;

    [Header("Conexión TCP")]
    public string host = "127.0.0.1";
    public int puerto = 5000;
    public bool conectarAlIniciar = true;
    public bool avanzarAutomaticamente = true;
    [Tooltip("Segundos reales entre cada comando STEP")]
    public float intervaloPaso = 0.25f;
    public int pasosPorEnvio = 1;

    [Header("Configuración de simulación en RESET")]
    public string escenario = "media";
    [Tooltip("Fijo | Heurística | Q")]
    public string controlador = "Heurística";
    public int semilla = 42;

    [Header("Alineación con tu modelo 3D de calles")]
    public float escalaMapa = 1.0f;
    public Vector3 offsetCalle = Vector3.zero;
    public float alturaCarrilY = 0.5f;
    public float velocidadInterpolacion = 12f;
    [Tooltip("Ajusta si el ángulo de Python requiere invertir o sumar 90° según el frente de tu cubo")]
    public float offsetYawGrados = -90f;
    public bool invertirYaw = true;

    [Header("Cubos de prueba")]
    public Vector3 tamanoAuto = new Vector3(1.2f, 0.8f, 2.2f);
    public bool showGuide = true;

    [Header("Guía visual del trazado (desde mapa_corredor.json)")]
    public string rutaJsonMapa = "mapa_corredor.json";
    public bool generarGuiaCeldasAlIniciar = true;
    public Vector3 tamanoGuiaCelda = new Vector3(0.45f, 0.15f, 0.45f);

    private TcpClient _cliente;
    private StreamReader _reader;
    private StreamWriter _writer;
    private float _temporizadorPaso;

    private readonly Dictionary<int, GameObject> _cubosVehiculos = new Dictionary<int, GameObject>();
    private readonly Dictionary<int, Vector3> _posicionesObjetivo = new Dictionary<int, Vector3>();
    private readonly Dictionary<int, Quaternion> _rotacionesObjetivo = new Dictionary<int, Quaternion>();
    private readonly Dictionary<string, Transform> _contenedoresSemaforo = new Dictionary<string, Transform>();
    private readonly Dictionary<string, Renderer> _esferasSemaforo = new Dictionary<string, Renderer>();
    private readonly Dictionary<string, Transform> _prefabsSemaforo = new Dictionary<string, Transform>();

    private Transform _contenedorVehiculos;
    private Transform _contenedorSemaforos;
    private Transform _contenedorGuia;

    private void Awake()
    {
        _contenedorVehiculos = new GameObject("Vehiculos_Cubos").transform;
        _contenedorVehiculos.SetParent(transform);

        _contenedorSemaforos = new GameObject("Semaforos_Cubos").transform;
        _contenedorSemaforos.SetParent(transform);

        _contenedorGuia = new GameObject("Guia_Trazado_Celdas").transform;
        _contenedorGuia.SetParent(transform);

        if (generarGuiaCeldasAlIniciar)
        {
            GenerarGuiaDesdeJson();
        }
    }

    private void Start()
    {
        if (conectarAlIniciar)
        {
            ConectarYReiniciar();
        }
    }

    [ContextMenu("Conectar y Resetear")]
    public void ConectarYReiniciar()
    {
        CerrarConexion();
        try
        {
            _cliente = new TcpClient();
            _cliente.Connect(host, puerto);
            NetworkStream stream = _cliente.GetStream();
            _reader = new StreamReader(stream, Encoding.UTF8);
            _writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true };

            EnviarComando($"{{\"cmd\":\"RESET\",\"escenario\":\"{escenario}\",\"controlador\":\"{controlador}\",\"semilla\":{semilla}}}");
        }
        catch (Exception ex)
        {
            Debug.LogError($"No se pudo conectar a {host}:{puerto} -> {ex.Message}");
        }
    }

    [ContextMenu("Avanzar 1 Paso (STEP)")]
    public void SolicitarPaso()
    {
        if (!EstaConectado()) return;
        EnviarComando($"{{\"cmd\":\"STEP\",\"pasos\":{Mathf.Max(1, pasosPorEnvio)}}}");
    }

    private void EnviarComando(string jsonCmd)
    {
        try
        {
            _writer.WriteLine(jsonCmd);
            string lineaRespuesta = _reader.ReadLine();
            if (!string.IsNullOrEmpty(lineaRespuesta))
            {
                EstadoSimulacionDto estado = JsonUtility.FromJson<EstadoSimulacionDto>(lineaRespuesta);
                if (estado != null && estado.vehiculos != null)
                {
                    ActualizarObjetos(estado);
                }
            }
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"Error en comunicación TCP: {ex.Message}");
            CerrarConexion();
        }
    }

    private GameObject CrearInstanciaVehiculo(int idVehiculo, Vector3 posicion, Quaternion rotacion)
    {
        GameObject instancia;

        if (prefabsVehiculos != null && prefabsVehiculos.Length > 0)
        {
            List<GameObject> validos = new List<GameObject>();
            foreach (GameObject p in prefabsVehiculos)
            {
                if (p != null) validos.Add(p);
            }

            if (validos.Count > 0)
            {
                int idxPrefab = Mathf.Abs(idVehiculo) % validos.Count;
                instancia = Instantiate(validos[idxPrefab], posicion, rotacion, _contenedorVehiculos);
            }
            else
            {
                instancia = GameObject.CreatePrimitive(PrimitiveType.Cube);
                instancia.transform.SetParent(_contenedorVehiculos);
                instancia.transform.localScale = tamanoAuto;
                instancia.transform.position = posicion;
                instancia.transform.rotation = rotacion;
            }
        }
        else
        {
            instancia = GameObject.CreatePrimitive(PrimitiveType.Cube);
            instancia.transform.SetParent(_contenedorVehiculos);
            instancia.transform.localScale = tamanoAuto;
            instancia.transform.position = posicion;
            instancia.transform.rotation = rotacion;
        }

        instancia.name = $"Vehiculo_{idVehiculo}";

        if (variarColorAutomaticamente)
        {
            AplicarColorVariado(instancia, idVehiculo);
        }

        return instancia;
    }

    private void AplicarColorVariado(GameObject objVehiculo, int idVehiculo)
    {
        Color colorElegido;
        System.Random rng = new System.Random(idVehiculo * 7919 + 17);

        if (usarPaletaColores && paletaColores != null && paletaColores.Length > 0)
        {
            colorElegido = paletaColores[rng.Next(paletaColores.Length)];
        }
        else
        {
            colorElegido = Color.HSVToRGB((float)rng.NextDouble(), 0.65f, 0.9f);
        }

        Renderer[] renderers = objVehiculo.GetComponentsInChildren<Renderer>();
        foreach (Renderer rend in renderers)
        {
            if (rend == null) continue;
            rend.material.color = colorElegido;
        }
    }

    private void ActualizarObjetos(EstadoSimulacionDto estado)
    {
        HashSet<int> idsActivos = new HashSet<int>();

        foreach (VehiculoDto v in estado.vehiculos)
        {
            idsActivos.Add(v.id);

            Vector3 destino = new Vector3(
                v.x * escalaMapa,
                alturaCarrilY,
                v.y * escalaMapa
            ) + offsetCalle;

            float ang = (invertirYaw ? -v.angulo : v.angulo) + offsetYawGrados;
            Quaternion rotDestino = Quaternion.Euler(0f, ang + 90f, 0f);

            if (!_cubosVehiculos.TryGetValue(v.id, out GameObject cubo))
            {
                cubo = CrearInstanciaVehiculo(v.id, destino, rotDestino);
                _cubosVehiculos[v.id] = cubo;
            }

            _posicionesObjetivo[v.id] = destino;
            _rotacionesObjetivo[v.id] = rotDestino;
        }

        List<int> paraBorrar = new List<int>();
        foreach (int idExistente in _cubosVehiculos.Keys)
        {
            if (!idsActivos.Contains(idExistente))
            {
                paraBorrar.Add(idExistente);
            }
        }
        foreach (int idBorrar in paraBorrar)
        {
            if (_cubosVehiculos[idBorrar] != null)
            {
                Destroy(_cubosVehiculos[idBorrar]);
            }
            _cubosVehiculos.Remove(idBorrar);
            _posicionesObjetivo.Remove(idBorrar);
            _rotacionesObjetivo.Remove(idBorrar);
        }

        if (mostrarSemaforos && estado.semaforos != null)
        {
            ActualizarSemaforos(estado.semaforos);
        }
    }

    [ContextMenu("Generar Guía de Celdas desde JSON")]
    public void GenerarGuiaDesdeJson()
    {
        if (showGuide == true)
        {
            if (_contenedorGuia == null)
            {
                _contenedorGuia = new GameObject("Guia_Trazado_Celdas").transform;
                _contenedorGuia.SetParent(transform);
            }

            if (!File.Exists(rutaJsonMapa))
            {
                Debug.LogWarning($"No se encontró '{rutaJsonMapa}'. Ejecuta 'python exportar_mapa.py' en VS Code.");
                return;
            }

            for (int i = _contenedorGuia.childCount - 1; i >= 0; i--)
            {
                GameObject hijo = _contenedorGuia.GetChild(i).gameObject;
                if (Application.isPlaying) Destroy(hijo);
                else DestroyImmediate(hijo);
            }

            string json = File.ReadAllText(rutaJsonMapa, Encoding.UTF8);
            MapaCorredorDto mapa = JsonUtility.FromJson<MapaCorredorDto>(json);
            if (mapa == null || mapa.celdas == null) return;

            foreach (CeldaMapaDto celda in mapa.celdas)
            {
                GameObject guia = GameObject.CreatePrimitive(PrimitiveType.Cube);
                guia.name = $"Guia_{celda.id}";
                guia.transform.SetParent(_contenedorGuia);
                guia.transform.localScale = tamanoGuiaCelda;
                guia.transform.position = new Vector3(
                    celda.x * escalaMapa,
                    alturaCarrilY - 0.25f,
                    celda.y * escalaMapa
                ) + offsetCalle;

                Renderer rend = guia.GetComponent<Renderer>();
                if (rend != null)
                {
                    if (celda.linea_alto) rend.material.color = Color.cyan;
                    else if (celda.tipo == "cajon") rend.material.color = Color.magenta;
                    else if (celda.tipo == "enlace") rend.material.color = new Color(0.6f, 0.6f, 0.6f);
                    else rend.material.color = new Color(0.25f, 0.25f, 0.25f);
                }
            }
        }
    }

    private Vector3 ObtenerOffsetPorLuz(string luz)
    {
        if (luz == "verde") return offsetLuzVerde;
        if (luz == "amarillo") return offsetLuzAmarillo;
        return offsetLuzRojo;
    }

    private Color ObtenerColorPorLuz(string luz)
    {
        if (luz == "verde") return Color.green;
        if (luz == "amarillo") return Color.yellow;
        return Color.red;
    }

    private void ActualizarSemaforos(List<SemaforoDto> semaforos)
    {
        foreach (SemaforoDto s in semaforos)
        {
            Vector3 basePos = new Vector3(
                s.x * escalaMapa,
                alturaCarrilY,
                s.y * escalaMapa
            ) + offsetCalle;

            float angSem = (invertirYaw ? -s.angulo : s.angulo) + offsetYawGrados;
            Quaternion rotSem = Quaternion.Euler(rotacionOffsetSemaforo) * Quaternion.Euler(0f, angSem, 0f);
            Vector3 posBaseSemaforo = basePos + (rotSem * offsetSemaforoGeneral);

            if (!_contenedoresSemaforo.TryGetValue(s.id, out Transform raizSem) || raizSem == null)
            {
                GameObject raizObj = new GameObject($"Sem_{s.id}");
                raizObj.transform.SetParent(_contenedorSemaforos);
                raizSem = raizObj.transform;
                _contenedoresSemaforo[s.id] = raizSem;

                if (prefabSemaforo != null)
                {
                    GameObject instPrefab = Instantiate(prefabSemaforo, raizSem);
                    instPrefab.name = $"PrefabSem_{s.id}";
                    instPrefab.transform.localPosition = Vector3.zero;
                    instPrefab.transform.localRotation = Quaternion.identity;
                    instPrefab.transform.localScale = escalaPrefabSemaforo;
                    _prefabsSemaforo[s.id] = instPrefab.transform;
                }

                GameObject esfera = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                esfera.name = $"EsferaLuz_{s.id}";
                esfera.transform.SetParent(raizSem);
                esfera.transform.localScale = Vector3.one * escalaEsferaSemaforo;
                _esferasSemaforo[s.id] = esfera.GetComponent<Renderer>();
            }

            raizSem.position = posBaseSemaforo;
            raizSem.rotation = rotSem;

            if (_prefabsSemaforo.TryGetValue(s.id, out Transform trPrefab) && trPrefab != null)
            {
                trPrefab.localScale = escalaPrefabSemaforo;
            }

            if (_esferasSemaforo.TryGetValue(s.id, out Renderer rendEsfera) && rendEsfera != null)
            {
                Transform trEsfera = rendEsfera.transform;
                trEsfera.localScale = Vector3.one * escalaEsferaSemaforo;
                trEsfera.localPosition = moverLuzSegunEstado ? ObtenerOffsetPorLuz(s.luz) : Vector3.zero;
                rendEsfera.material.color = ObtenerColorPorLuz(s.luz);
            }
        }
    }

    private void Update()
    {
        if (avanzarAutomaticamente && EstaConectado())
        {
            _temporizadorPaso += Time.deltaTime;
            if (_temporizadorPaso >= intervaloPaso)
            {
                _temporizadorPaso = 0f;
                SolicitarPaso();
            }
        }

        float factor = Time.deltaTime * velocidadInterpolacion;
        foreach (var kvp in _posicionesObjetivo)
        {
            if (_cubosVehiculos.TryGetValue(kvp.Key, out GameObject cubo) && cubo != null)
            {
                cubo.transform.position = Vector3.Lerp(cubo.transform.position, kvp.Value, factor);
                if (_rotacionesObjetivo.TryGetValue(kvp.Key, out Quaternion rotObj))
                {
                    cubo.transform.rotation = Quaternion.Slerp(cubo.transform.rotation, rotObj, factor);
                }
            }
        }
    }

    private bool EstaConectado()
    {
        return _cliente != null && _cliente.Connected && _writer != null && _reader != null;
    }

    private void CerrarConexion()
    {
        try { _reader?.Close(); } catch { }
        try { _writer?.Close(); } catch { }
        try { _cliente?.Close(); } catch { }
        _reader = null;
        _writer = null;
        _cliente = null;
    }

    private void OnDestroy()
    {
        CerrarConexion();
    }
}