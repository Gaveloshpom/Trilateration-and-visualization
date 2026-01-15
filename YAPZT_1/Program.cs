using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;
using MathNet.Numerics.Optimization;
using Newtonsoft.Json;
using System;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
//using System.Numerics;
using System.Text;

namespace YAPZT_1
{
    public class StationData
    {
        public double Latitude { get; set; }
        public double Longitude { get; set; }
        public double Altitude { get; set; }
        public double Distance { get; set; }
    }

    public class InputData
    {
        public List<StationData> Stations { get; set; }
    }

    // Константи WGS84
    public static class WGS84
    {
        public const double A = 6378137.0;                           // м
        public const double F = 1.0 / 298.257223563;
        public static readonly double B = A * (1 - F);
        public static readonly double E2 = F * (2 - F);
        public static readonly double EP2 = (A * A - B * B) / (B * B);
    }

    public static class GeoConverter
    {
        public static double[] LlaToEcef(double lat, double lon, double alt)
        {
            double latRad = DegreesToRadians(lat);
            double lonRad = DegreesToRadians(lon);
            double sinLat = Math.Sin(latRad);
            double cosLat = Math.Cos(latRad);

            double N = WGS84.A / Math.Sqrt(1 - WGS84.E2 * sinLat * sinLat);

            double X = (N + alt) * cosLat * Math.Cos(lonRad);
            double Y = (N + alt) * cosLat * Math.Sin(lonRad);
            double Z = ((1 - WGS84.E2) * N + alt) * sinLat;

            return new double[] { X, Y, Z };
        }

        public static double[] EcefToLla(double x, double y, double z)
        {
            double p = Math.Sqrt(x * x + y * y);
            double lonRad = Math.Atan2(y, x);

            double E_sq = WGS84.A * WGS84.A - WGS84.B * WGS84.B;
            double F = 54 * WGS84.B * WGS84.B * z * z;
            double G = p * p + (1 - WGS84.E2) * z * z - WGS84.E2 * E_sq;
            double c = (WGS84.E2 * WGS84.E2 * F * p * p) / (G * G * G);
            double s = Math.Pow(1 + c + Math.Sqrt(c * c + 2 * c), 1.0 / 3.0);
            double P_term = (s + 1.0 / s + 1);
            P_term *= P_term * G * G;
            double P = F / (3 * P_term);
            double Q = Math.Sqrt(1 + 2 * WGS84.E2 * WGS84.E2 * P);

            double r0 = -P * WGS84.E2 * p / (1 + Q) + Math.Sqrt(
                0.5 * WGS84.A * WGS84.A * (1 + 1.0 / Q) -
                P * (1 - WGS84.E2) * z * z / (Q * (1 + Q)) -
                0.5 * P * p * p
            );

            double U = Math.Sqrt((p - WGS84.E2 * r0) * (p - WGS84.E2 * r0) + z * z);
            double V = Math.Sqrt((p - WGS84.E2 * r0) * (p - WGS84.E2 * r0) + (1 - WGS84.E2) * z * z);
            double z0 = WGS84.B * WGS84.B * z / (WGS84.A * V);

            double alt = U * (1 - WGS84.B * WGS84.B / (WGS84.A * V));
            double latRad = Math.Atan((z + WGS84.EP2 * z0) / p);

            return new double[]
            {
                RadiansToDegrees(latRad),
                RadiansToDegrees(lonRad),
                alt
            };
        }

        public static double DegreesToRadians(double deg) => deg * Math.PI / 180.0;

        public static double RadiansToDegrees(double rad) => rad * 180.0 / Math.PI;
    }

    public static class TrilaterationHelper
    {
        public static (Vector<double> Position, Matrix<double> Covariance, Vector<double> StdDev) TrilaterationWithErrors(
            double[][] stationsEcef, double[] distances)
        {
            if (stationsEcef.Length != distances.Length)
                throw new ArgumentException("Number of stations must match number of distances.");

            var stations = stationsEcef.Select(s => Vector<double>.Build.Dense(s)).ToArray();
            int n = stations.Length;
            var x0 = stations.Aggregate(Vector<double>.Build.Dense(3), (a, v) => a + v) / n;

            // Cost function: 1/2 * sum(residuals^2)
            Func<Vector<double>, double> cost = p =>
            {
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double r = (stations[i] - p).L2Norm() - distances[i];
                    sum += r * r;
                }
                return 0.5 * sum;
            };

            var minimizer = new NelderMeadSimplex(1e-8, 10000);
            var result = minimizer.FindMinimum(ObjectiveFunction.Value(cost), x0);
            var pos = result.MinimizingPoint;

            // Residuals
            var residuals = Vector<double>.Build.Dense(n);
            for (int i = 0; i < n; i++)
                residuals[i] = (stations[i] - pos).L2Norm() - distances[i];

            // Jacobian (аналітичний)
            var J = Matrix<double>.Build.Dense(n, 3);
            for (int i = 0; i < n; i++)
            {
                var d = pos - stations[i];
                double norm = d.L2Norm();
                if (norm < 1e-10) norm = 1e-10;
                J.SetRow(i, d / norm);
            }

            int m = 3;
            int dof = n - m;
            if (dof <= 0)
            {
                Console.WriteLine("Попередження: Недостатньо станцій для оцінки похибки!");
                return (pos, null, null);
            }

            double rss = residuals.PointwiseMultiply(residuals).Sum();
            double sigma2 = rss / dof;

            try
            {
                var JTJ = J.TransposeThisAndMultiply(J);
                var JTJ_inv = JTJ.Inverse();
                var cov = JTJ_inv * sigma2;
                var std = cov.Diagonal().PointwiseSqrt();

                return (pos, cov, std);
            }
            catch
            {
                Console.WriteLine("Помилка: Якобіан вироджений.");
                return (pos, null, null);
            }
        }

        public static Vector<double> GetLlaErrors(double[] posLla, Matrix<double> covEcef)
        {
            double latDeg = posLla[0], lonDeg = posLla[1], alt = posLla[2];
            double lat = GeoConverter.DegreesToRadians(latDeg);
            double lon = GeoConverter.DegreesToRadians(lonDeg);

            double sLat = Math.Sin(lat), cLat = Math.Cos(lat);
            double sLon = Math.Sin(lon), cLon = Math.Cos(lon);

            double N = WGS84.A / Math.Sqrt(1 - WGS84.E2 * sLat * sLat);
            double M = WGS84.A * (1 - WGS84.E2) / Math.Pow(1 - WGS84.E2 * sLat * sLat, 1.5);

            var J = Matrix<double>.Build.Dense(3, 3);
            J[0, 0] = -sLat * cLon / (M + alt);
            J[0, 1] = -sLat * sLon / (M + alt);
            J[0, 2] = cLat / (M + alt);

            J[1, 0] = -sLon / ((N + alt) * cLat);
            J[1, 1] = cLon / ((N + alt) * cLat);
            J[1, 2] = 0;

            J[2, 0] = cLat * cLon;
            J[2, 1] = cLat * sLon;
            J[2, 2] = sLat;

            var covLla = J * covEcef * J.Transpose();
            var stdRad = covLla.Diagonal().PointwiseSqrt();

            var stdDeg = stdRad.Clone();
            stdDeg[0] *= 180.0 / Math.PI;
            stdDeg[1] *= 180.0 / Math.PI;
            // stdDeg[2] — вже в метрах

            return stdDeg;
        }
    }

    public static class MapGenerator
    {
        public static void ShowInteractiveMap(
            (double lat, double lon, double alt)[] stations,
            double[] distances,
            double[] planeLla)
        {
            string html = GenerateHtml(stations, distances, planeLla);

            string filePath = Path.Combine(Path.GetTempPath(), "trilateration_map.html");
            File.WriteAllText(filePath, html);
            Process.Start(new ProcessStartInfo(filePath) { UseShellExecute = true });
        }

        private static string GenerateHtml(
            (double lat, double lon, double alt)[] stations,
            double[] distances,
            double[] planeLla)
        {
            var ci = CultureInfo.InvariantCulture;
            string stationJs = "";
            for (int i = 0; i < stations.Length; i++)
            {
                stationJs += $@"
                    var marker{i} = L.marker([{stations[i].lat.ToString(ci)}, {stations[i].lon.ToString(ci)}])
                        .addTo(map)
                        .bindPopup('Станція {i + 1}<br>({stations[i].lat:F5}, {stations[i].lon:F5})');
                    var circle{i} = L.circle([{stations[i].lat.ToString(ci)}, {stations[i].lon.ToString(ci)}], {{
                        color: 'blue',
                        fillOpacity: 0.05,
                        radius: {distances[i].ToString(ci)}
                    }}).addTo(map);
                    L.polyline([[{stations[i].lat.ToString(ci)}, {stations[i].lon.ToString(ci)}], [{planeLla[0].ToString(ci)}, {planeLla[1].ToString(ci)}]], {{
                        color: 'gray',
                        weight: 1
                    }}).addTo(map);
                ";
            }

            string html = $@"
                <!DOCTYPE html>
                <html lang='uk'>
                <head>
                    <meta charset='utf-8' />
                    <title>Трілатерація — інтерактивна карта</title>
                    <link rel='stylesheet' href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css' />
                    <script src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'></script>
                    <style>
                        html, body, #map {{ height: 100%; margin: 0; padding: 0; }}
                    </style>
                </head>
                <body>
                    <div id='map'></div>
                    <script>
                        var map = L.map('map').setView([{planeLla[0].ToString(ci)}, {planeLla[1].ToString(ci)}], 9);
                        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
                            maxZoom: 15,
                            attribution: '&copy; OpenStreetMap contributors'
                        }}).addTo(map);

                        {stationJs}

                        var plane = L.marker([{planeLla[0].ToString(ci)}, {planeLla[1].ToString(ci)}], {{
                            icon: L.icon({{
                                iconUrl: 'https://cdn-icons-png.flaticon.com/512/992/992651.png',
                                iconSize: [32, 32],
                                iconAnchor: [16, 16]
                            }})
                        }}).addTo(map)
                        .bindPopup('Літак<br>({planeLla[0]:F5}, {planeLla[1]:F5})');

                    </script>
                </body>
                </html>";
            return html;
        }
    }

    class Program
    {
        private static double ReadDouble(string prompt, double min = double.MinValue, double max = double.MaxValue)
        {
            double result = 0.0;
            bool isValid = false;

            // Використовуємо CultureInfo.InvariantCulture, щоб завжди очікувати десятковий роздільник '.'
            CultureInfo ci = CultureInfo.InvariantCulture;

            while (!isValid)
            {
                Console.Write(prompt);
                string input = Console.ReadLine();

                if (double.TryParse(input, NumberStyles.Any, ci, out result))
                {
                    if (result >= min && result <= max)
                    {
                        isValid = true;
                    }
                    else
                    {
                        Console.WriteLine($"Помилка: Значення має бути в діапазоні від {min:F2} до {max:F2}.");
                    }
                }
                else
                {
                    Console.WriteLine("Помилка: Невірний формат числа. Використовуйте крапку '.' як десятковий роздільник.");
                }
            }
            return result;
        }

        private static bool LoadDataFromJson(string filePath, out List<(double lat, double lon, double alt)> stationsLlaList, out List<double> distancesList)
        {
            stationsLlaList = new List<(double lat, double lon, double alt)>();
            distancesList = new List<double>();

            try
            {
                // Завантаження вмісту файлу
                string jsonContent = File.ReadAllText(filePath);

                // Десеріалізація об'єкта InputData
                var inputData = JsonConvert.DeserializeObject<InputData>(jsonContent);

                if (inputData == null || inputData.Stations == null || inputData.Stations.Count < 4)
                {
                    Console.WriteLine("Помилка: Файл JSON не містить коректних даних або менше 4 станцій.");
                    return false;
                }

                // Перетворення завантажених даних у потрібний формат
                foreach (var station in inputData.Stations)
                {
                    stationsLlaList.Add((station.Latitude, station.Longitude, station.Altitude));
                    distancesList.Add(station.Distance);
                }

                Console.WriteLine($"Успішно завантажено {stationsLlaList.Count} станцій з файлу {filePath}.");
                return true;
            }
            catch (FileNotFoundException)
            {
                Console.WriteLine($"Помилка: Файл '{filePath}' не знайдено.");
            }
            catch (JsonException ex)
            {
                Console.WriteLine($"Помилка десеріалізації JSON: {ex.Message}");
                Console.WriteLine("Переконайтеся, що файл має правильний формат (приклад у README).");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Виникла несподівана помилка при читанні файлу: {ex.Message}");
            }
            return false;
        }

        private static void RunManualInput(List<(double lat, double lon, double alt)> stationsLlaList, List<double> distancesList)
        {
            Console.WriteLine("--------------------------------------");
            Console.WriteLine("Введіть дані базових станцій (LLA) та виміряні відстані.");
            Console.WriteLine("Для завершення введення введіть '0' замість широти.");

            int stationCount = 0;

            while (true)
            {
                Console.WriteLine($"\n--- Станція {++stationCount} ---");
                double lat = ReadDouble("Широта (градуси, наприклад, 50.45, або 0 для завершення): ", -90, 90);

                if (lat == 0.0 && stationCount > 4)
                {
                    stationCount--;
                    break;
                }
                if (lat == 0.0 && stationCount <= 4)
                {
                    Console.WriteLine("Потрібно ввести мінімум 4 станції для надійної оцінки похибки.");
                    stationCount--;
                    continue;
                }

                double lon = ReadDouble("Довгота (градуси, наприклад, 30.52): ", -180, 180);
                double alt = ReadDouble("Висота станції (метри, наприклад, 150.0): ", -500, 10000);
                double dist = ReadDouble("Виміряна відстань до об'єкта (метри, наприклад, 45000.0): ", 0.0);

                stationsLlaList.Add((lat, lon, alt));
                distancesList.Add(dist);
            }
        }

        private static void RunTrilateration(List<(double lat, double lon, double alt)> stationsLlaList, List<double> distancesList)
        {
            if (stationsLlaList.Count < 4)
            {
                Console.WriteLine("\nПомилка: Для роботи алгоритму та оцінки похибки потрібні дані мінімум 4-х станцій.");
                return;
            }

            var stationsLla = stationsLlaList.ToArray();
            var distances = distancesList.ToArray();

            // LLA -> ECEF
            var stationsEcef = stationsLla.Select(s => GeoConverter.LlaToEcef(s.lat, s.lon, s.alt)).ToArray();

            // Трилатерація та оцінка похибок
            var (posEcef, covEcef, stdEcef) = TrilaterationHelper.TrilaterationWithErrors(stationsEcef, distances);

            if (posEcef == null || covEcef == null)
            {
                Console.WriteLine("\nНе вдалося знайти розв'язок (ймовірно, через вироджений Якобіан або недостатню кількість станцій).");
                return;
            }

            // ECEF -> LLA
            var posLla = GeoConverter.EcefToLla(posEcef[0], posEcef[1], posEcef[2]);

            // Перетворення похибок ECEF -> LLA
            var stdLla = TrilaterationHelper.GetLlaErrors(posLla, covEcef);

            // Виведення результатів
            Console.WriteLine("\n" + new string('=', 60));
            Console.WriteLine("          *** РЕЗУЛЬТАТ РОЗРАХУНКУ ПОЗИЦІЇ ***");
            Console.WriteLine(new string('=', 60));

            Console.WriteLine($"Розрахована позиція (ECEF, м):");
            Console.WriteLine($"  X: {posEcef[0],18:F3} м ± {stdEcef[0]:F3} м");
            Console.WriteLine($"  Y: {posEcef[1],18:F3} м ± {stdEcef[1]:F3} м");
            Console.WriteLine($"  Z: {posEcef[2],18:F3} м ± {stdEcef[2]:F3} м");
            Console.WriteLine(new string('-', 60));

            Console.WriteLine($"Розрахована позиція (LLA, WGS84):");
            Console.WriteLine($"  Широта (Lat):  {posLla[0],18:F6}° ± {stdLla[0]:F8}°");
            Console.WriteLine($"  Довгота (Lon): {posLla[1],18:F6}° ± {stdLla[1]:F8}°");
            Console.WriteLine($"  Висота (Alt):  {posLla[2],18:F2} м ± {stdLla[2]:F2} м");
            Console.WriteLine(new string('=', 60));

            // Перевірка зворотного перетворення
            Console.WriteLine("\nПеревірка конвертації LLA <-> ECEF (для позиції 50.4501, 30.5234, 200.0):");
            var test = GeoConverter.LlaToEcef(50.4501, 30.5234, 200.0);
            var back = GeoConverter.EcefToLla(test[0], test[1], test[2]);
            Console.WriteLine($"Вихід: 50.450100, 30.523400, 200.00");
            Console.WriteLine($"Назад: {back[0]:F6}, {back[1]:F6}, {back[2]:F2}");

            Console.WriteLine("\n");
            Console.WriteLine("\nОбчислення завершено.");
            MapGenerator.ShowInteractiveMap(stationsLla, distances, posLla);
        }

        //static void Main()
        //{
        //    Console.OutputEncoding = Encoding.UTF8;
        //    Console.WriteLine("=== Консольна Трілатерація WGS84 ===");

        //    bool running = true;
        //    while (running)
        //    {
        //        List<(double lat, double lon, double alt)> stationsLlaList = new List<(double lat, double lon, double alt)>();
        //        List<double> distancesList = new List<double>();
        //        bool dataLoaded = false;

        //        Console.WriteLine("--------------------------------------");
        //        Console.WriteLine("Оберіть метод введення даних:");
        //        Console.WriteLine("1: Ввести дані вручну");
        //        Console.WriteLine("2: Завантажити дані з JSON файлу (data.json)");
        //        Console.WriteLine("3: Вийти з програми");
        //        Console.Write("Ваш вибір (1, 2 або 3): ");

        //        string choice = Console.ReadLine();

        //        try
        //        {
        //            if (choice == "2")
        //            {
        //                Console.Write("Введіть шлях до JSON файлу (наприклад, data.json): ");
        //                string filePath = Console.ReadLine();
        //                dataLoaded = LoadDataFromJson(filePath, out stationsLlaList, out distancesList);
        //            }
        //            else if (choice == "1")
        //            {
        //                RunManualInput(stationsLlaList, distancesList);
        //                dataLoaded = stationsLlaList.Count >= 4;
        //            }
        //            else if (choice == "3")
        //            {
        //                running = false;
        //                Console.WriteLine("Програма завершує роботу. До побачення!");
        //                break;
        //            }
        //            else
        //            {
        //                Console.WriteLine("Невірний вибір. Спробуйте ще раз.");
        //                continue;
        //            }

        //            if (dataLoaded)
        //            {
        //                RunTrilateration(stationsLlaList, distancesList);
        //            }
        //        }
        //        catch (Exception ex)
        //        {
        //            Console.WriteLine($"\nКритична помилка виконання: {ex.Message}");
        //            Console.WriteLine("Будь ласка, спробуйте знову ввести коректні дані.");
        //        }

        //        if (running)
        //        {
        //            Console.WriteLine("\nНатисніть Enter для продовження...");
        //            Console.ReadLine();
        //        }
        //    }
        //}

        static void Main()
        {
            Console.OutputEncoding = Encoding.UTF8;
            var stationsLla = new (double lat, double lon, double alt)[] // значення мають бути в градусах
            {
                (50.26, 31.18, 100.0),
                (50.22, 30.27, 200.0),
                (50.78, 30.12, 130.0),
                (50.75, 30.89, 250.0)
            };
            

            double[] distances = { 51000.0, 32290.0, 47000.0, 42500.0 };

            // LLA -> ECEF 
            var stationsEcef = stationsLla.Select(s => GeoConverter.LlaToEcef(s.lat, s.lon, s.alt)).ToArray();

            var (posEcef, covEcef, stdEcef) = TrilaterationHelper.TrilaterationWithErrors(stationsEcef, distances);

            if (posEcef == null || covEcef == null)
            {
                Console.WriteLine("Не вдалося знайти розв'язок.");
                return;
            }

            Console.WriteLine("\nРозрахована позиція (ECEF, м):");
            Console.WriteLine($"X: {posEcef[0]:F3} ± {stdEcef[0]:F3} м");
            Console.WriteLine($"Y: {posEcef[1]:F3} ± {stdEcef[1]:F3} м");
            Console.WriteLine($"Z: {posEcef[2]:F3} ± {stdEcef[2]:F3} м");

            // ECEF -> LLA 
            var posLla = GeoConverter.EcefToLla(posEcef[0], posEcef[1], posEcef[2]);

            var stdLla = TrilaterationHelper.GetLlaErrors(posLla, covEcef);

            // Відносні похибки 
            double[] relErr = new double[3];
            for (int i = 0; i < 3; i++)
            {
                double val = Math.Abs(posLla[i]);
                relErr[i] = val > 1e-10 ? stdLla[i] / val * 100.0 : 0.0;
            }

            Console.WriteLine("\n" + new string('=', 50));
            Console.WriteLine("   РЕЗУЛЬТАТ: Позиція (LLA)");
            Console.WriteLine(new string('=', 50));
            Console.WriteLine($"Широта:  {posLla[0]:F6}°");
            Console.WriteLine($"Довгота: {posLla[1]:F6}°");
            Console.WriteLine($"Висота:  {posLla[2]:F2} м");
            Console.WriteLine(new string('-', 50));
            Console.WriteLine("   Абсолютні похибки");
            Console.WriteLine($"ΔШ: {stdLla[0]:F8}°");
            Console.WriteLine($"ΔД: {stdLla[1]:F8}°");
            Console.WriteLine($"ΔВ: {stdLla[2]:F2} м");
            Console.WriteLine(new string('-', 50));
            Console.WriteLine("   Відносні похибки (%)");
            Console.WriteLine($"%Ш: {relErr[0]:F4} %");
            Console.WriteLine($"%Д: {relErr[1]:F4} %");
            Console.WriteLine($"%В: {relErr[2]:F4} %");

            Console.WriteLine("\nПеревірка: LLA → ECEF → LLA");
            var test = GeoConverter.LlaToEcef(50.4501, 30.5234, 200.0);
            var back = GeoConverter.EcefToLla(test[0], test[1], test[2]);
            Console.WriteLine($"Вихід:  50.450100, 30.523400, 200.00");
            Console.WriteLine($"Назад:  {back[0]:F6}, {back[1]:F6}, {back[2]:F2}");

            MapGenerator.ShowInteractiveMap(stationsLla, distances, posLla);
        }
    }
}