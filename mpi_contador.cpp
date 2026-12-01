#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <algorithm>
#include <cstring>
#include <mpi.h>

constexpr size_t MAX_LEN = 16;

struct RegistroSerializado {
    char palabra[MAX_LEN];
    int conteo;
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char nombre_host[MPI_MAX_PROCESSOR_NAME];
    int len_host = 0;
    MPI_Get_processor_name(nombre_host, &len_host);

    std::vector<char> arreglo_palabras;
    size_t total_palabras = 0;

    // --- 1. LECTURA DE ARCHIVO EN NODO MAESTRO (FUERA DEL CRONOMETRO) ---
    if (rank == 0) {
        std::ifstream archivo("palabras.txt");
        if (!archivo.is_open()) {
            std::cerr << "Error: No se pudo abrir palabras.txt en Rank 0\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        arreglo_palabras.reserve(11000000 * MAX_LEN);
        std::string palabra_tmp;
        while (archivo >> palabra_tmp) {
            size_t offset = total_palabras * MAX_LEN;
            arreglo_palabras.resize(offset + MAX_LEN, '\0');
            std::strncpy(&arreglo_palabras[offset], palabra_tmp.c_str(), MAX_LEN - 1);
            total_palabras++;
        }
        archivo.close();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double inicio = MPI_Wtime();

    // --- 2. DISTRIBUCION Y PROCESAMIENTO EN RED (CRONOMETRADO) ---
    unsigned long long total_ull = static_cast<unsigned long long>(total_palabras);
    MPI_Bcast(&total_ull, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    total_palabras = static_cast<size_t>(total_ull);

    std::vector<int> sendcounts(size, 0);
    std::vector<int> displs(size, 0);

    int primer_worker = (size >= 5) ? 1 : 0;
    int num_workers = size - primer_worker;
    size_t base = total_palabras / num_workers;
    size_t resto = total_palabras % num_workers;

    size_t desplazamiento_palabras = 0;
    for (int r = primer_worker; r < size; ++r) {
        size_t mis_palabras = base + ((r - primer_worker) < static_cast<int>(resto) ? 1 : 0);
        sendcounts[r] = static_cast<int>(mis_palabras * MAX_LEN);
        displs[r] = static_cast<int>(desplazamiento_palabras * MAX_LEN);
        desplazamiento_palabras += mis_palabras;
    }

    int mis_bytes = sendcounts[rank];
    size_t mis_palabras = mis_bytes / MAX_LEN;
    std::vector<char> buffer_local(mis_bytes > 0 ? mis_bytes : 1, '\0');

    MPI_Scatterv(
        rank == 0 ? arreglo_palabras.data() : nullptr,
        sendcounts.data(),
        displs.data(),
        MPI_CHAR,
        buffer_local.data(),
        mis_bytes,
        MPI_CHAR,
        0,
        MPI_COMM_WORLD
    );

    std::unordered_map<std::string_view, int> conteo_local;
    conteo_local.reserve(4096);
    for (size_t i = 0; i < mis_palabras; ++i) {
        std::string_view sv(&buffer_local[i * MAX_LEN]);
        conteo_local[sv]++;
    }

    std::vector<RegistroSerializado> envios;
    envios.reserve(conteo_local.size());
    for (const auto& par : conteo_local) {
        RegistroSerializado reg{};
        std::strncpy(reg.palabra, par.first.data(), MAX_LEN - 1);
        reg.conteo = par.second;
        envios.push_back(reg);
    }

    int mi_num_registros = static_cast<int>(envios.size());
    std::vector<int> recv_counts(size, 0);
    MPI_Gather(&mi_num_registros, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> recv_bytes(size, 0);
    std::vector<int> recv_displs(size, 0);
    int total_registros = 0;
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            recv_bytes[r] = recv_counts[r] * static_cast<int>(sizeof(RegistroSerializado));
            recv_displs[r] = total_registros * static_cast<int>(sizeof(RegistroSerializado));
            total_registros += recv_counts[r];
        }
    }

    std::vector<RegistroSerializado> todos_registros(rank == 0 ? total_registros : 1);
    MPI_Gatherv(
        envios.data(),
        mi_num_registros * static_cast<int>(sizeof(RegistroSerializado)),
        MPI_BYTE,
        todos_registros.data(),
        recv_bytes.data(),
        recv_displs.data(),
        MPI_BYTE,
        0,
        MPI_COMM_WORLD
    );

    std::vector<std::pair<std::string, int>> resultados;
    if (rank == 0) {
        std::unordered_map<std::string, int> conteo_final;
        conteo_final.reserve(4096);
        for (int i = 0; i < total_registros; ++i) {
            conteo_final[todos_registros[i].palabra] += todos_registros[i].conteo;
        }
        resultados.reserve(conteo_final.size());
        for (const auto& par : conteo_final) {
            resultados.emplace_back(par.first, par.second);
        }
        std::sort(resultados.begin(), resultados.end());
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double fin = MPI_Wtime();

    // --- 3. IMPRESION DE RESULTADOS (FUERA DEL CRONOMETRO) ---
    if (rank == 0) {
        for (const auto& par : resultados) {
            std::cout << par.first << ": " << par.second << "\n";
        }
        std::cout << "========================================\n";
        std::cout << "Equipo: Equipo 05\n";
        std::cout << "Integrantes:\n";
        std::cout << "  - Longoria Flores Cesar\n";
        std::cout << "  - Molina Alvarado Alvaro Moises\n";
        std::cout << "  - Pantoja Araiza Ismael\n";
        std::cout << "----------------------------------------\n";
        std::cout << "MODALIDAD: MPI (RED)\n";
        std::cout << "Nodo maestro: " << nombre_host << " (0% procesamiento)\n";
        std::cout << "Procesos totales: " << size << " | Nodos trabajadores en red: " << num_workers << "\n";
        std::cout << "Total de palabras procesadas: " << total_palabras << "\n";
        std::cout << "Palabras unicas identificadas: " << resultados.size() << "\n";
        std::cout << "Tiempo de procesamiento en red: " << (fin - inicio) << " segundos\n";
        std::cout << "========================================\n";
    }

    MPI_Finalize();
    return 0;
}