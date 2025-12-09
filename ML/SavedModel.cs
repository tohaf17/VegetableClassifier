using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Classifier.ML;

namespace Classifier.ML
{
    [Serializable]
    public class SavedModel
    {
        public List<DataSample> Samples { get; set; }
        public string[] Labels { get; set; }
    }
}
