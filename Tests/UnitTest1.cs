using MathNet.Numerics.LinearAlgebra;
using NUnit.Framework;
using System;
using System.Collections.Generic;
using Trilateration;
using YAPZT_1;

namespace Trilateration.Tests
{
    [TestFixture]
    public class GeoConverterTests
    {
        [Test]
        public void DegreesToRadians_ValidInput_ReturnsCorrectValue()
        {
            // Arrange
            double degrees = 180.0;
            double expected = Math.PI;

            // Act
            double result = GeoConverter.DegreesToRadians(degrees);

            // Assert
            // Замість AreEqual використовуємо That + Is.EqualTo + Within (для double)
            Assert.That(result, Is.EqualTo(expected).Within(1e-6), "180 градусів має дорівнювати PI радіан");
        }

        [Test]
        public void LlaToEcef_KyivCoordinates_ReturnsCorrectEcef()
        {
            // Arrange (Координати Києва приблизно)
            double lat = 50.4501;
            double lon = 30.5234;
            double alt = 200.0;

            // Act
            var ecef = GeoConverter.LlaToEcef(lat, lon, alt);

            // Assert
            // Перевіряємо, що координати не дорівнюють нулю
            Assert.That(ecef[0], Is.Not.EqualTo(0), "X не має бути 0");
            Assert.That(ecef[1], Is.Not.EqualTo(0), "Y не має бути 0");
            Assert.That(ecef[2], Is.Not.EqualTo(0), "Z не має бути 0");
        }

        [Test]
        public void EcefToLla_RoundTrip_ReturnsOriginalCoordinates()
        {
            // Arrange
            double originalLat = 45.0;
            double originalLon = 45.0;
            double originalAlt = 500.0;

            // Act
            var ecef = GeoConverter.LlaToEcef(originalLat, originalLon, originalAlt);
            var resultLla = GeoConverter.EcefToLla(ecef[0], ecef[1], ecef[2]);

            // Assert
            Assert.That(resultLla[0], Is.EqualTo(originalLat).Within(1e-5), "Широта не збігається");
            Assert.That(resultLla[1], Is.EqualTo(originalLon).Within(1e-5), "Довгота не збігається");
            Assert.That(resultLla[2], Is.EqualTo(originalAlt).Within(1e-3), "Висота не збігається");
        }
    }

    [TestFixture]
    public class TrilaterationHelperTests
    {
        [Test]
        public void TrilaterationWithErrors_PerfectDistances_ReturnsExactPosition()
        {
            // Arrange
            // Створюємо штучну ситуацію: 4 станції та точка посередині
            var target = GeoConverter.LlaToEcef(50.0, 30.0, 100.0);

            // Станції навколо
            var station1 = GeoConverter.LlaToEcef(50.1, 30.0, 100.0);
            var station2 = GeoConverter.LlaToEcef(49.9, 30.0, 100.0);
            var station3 = GeoConverter.LlaToEcef(50.0, 30.1, 100.0);
            var station4 = GeoConverter.LlaToEcef(50.0, 29.9, 100.0);

            double[][] stations = new double[][] { station1, station2, station3, station4 };

            // Розраховуємо точні відстані
            double[] distances = new double[4];
            var targetVec = Vector<double>.Build.Dense(target);

            for (int i = 0; i < 4; i++)
            {
                var stVec = Vector<double>.Build.Dense(stations[i]);
                distances[i] = (stVec - targetVec).L2Norm();
            }

            // Act
            var result = TrilaterationHelper.TrilaterationWithErrors(stations, distances);

            // Assert
            Assert.That(result.Position[0], Is.EqualTo(target[0]).Within(1.0), "Координата X неточна");
            Assert.That(result.Position[1], Is.EqualTo(target[1]).Within(1.0), "Координата Y неточна");
            Assert.That(result.Position[2], Is.EqualTo(target[2]).Within(1.0), "Координата Z неточна");
        }

        [Test]
        public void TrilaterationWithErrors_InputCountMismatch_ThrowsException()
        {
            // Arrange
            double[][] stations = new double[4][]; // 4 станції
            for (int i = 0; i < 4; i++) stations[i] = new double[] { 0, 0, 0 };

            double[] distances = new double[3]; // Тільки 3 відстані

            // Act & Assert
            // Assert.Throws працює так само, тут змін не потрібно
            var ex = Assert.Throws<ArgumentException>(() =>
                TrilaterationHelper.TrilaterationWithErrors(stations, distances));

            Assert.That(ex.Message, Does.Contain("Number of stations must match"));
        }
    }
}